"""Live telemetry buffer with optional SQLite persistence, cached scoring,
per-asset thresholds, and automatic alert recording.

The model needs history to score (24 h minimum, 168 h for the long-window features), so "realtime"
here means: keep a bounded ring buffer of recent hours per building (optionally backed by SQLite
WAL so readings survive restarts), cache scored frames until new readings or threshold changes
arrive, and score through the *same* causal feature builder used in training.

Causality is preserved because the feature builder only ever looks backwards, so appending a new hour
cannot change the score of an earlier hour.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.load import feature_columns
from src.features.build_features import build_feature_frame
from src.inference.service import AnomalyScorer
from src.utils.config import GROUP_COL, TIME_COL, VALUE_COL

# Hours of history kept per building. 2200 covers the 720 h feature window with headroom.
BUFFER_HOURS = 2200
# Hard cap on time span fed into hourly grid construction (guards against multi-year gap OOM).
MAX_SPAN_HOURS = BUFFER_HOURS * 2
# Rows returned per poll at most, so a big catch-up cannot flood the dashboard.
DEFAULT_LIMIT = 500


def _norm_ts(raw) -> pd.Timestamp | None:
    """Parse any ISO/Timestamp into tz-naive UTC so seeded and 'Z'-suffixed inputs compare cleanly."""
    ts = pd.to_datetime(raw, errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


@dataclass
class BuildingBuffer:
    points: deque[tuple[pd.Timestamp, float]]
    updated_at: float

    def frame(self) -> pd.DataFrame:
        if not self.points:
            return pd.DataFrame({TIME_COL: [], VALUE_COL: []})
        df = pd.DataFrame(list(self.points), columns=[TIME_COL, VALUE_COL])
        df = df.sort_values(TIME_COL).drop_duplicates(subset=[TIME_COL], keep="last")
        if len(df) > BUFFER_HOURS:
            df = df.tail(BUFFER_HOURS)
        if len(df) >= 2:
            max_ts = df[TIME_COL].iloc[-1]
            min_ts = df[TIME_COL].iloc[0]
            if (max_ts - min_ts) > pd.Timedelta(hours=MAX_SPAN_HOURS):
                cutoff = max_ts - pd.Timedelta(hours=BUFFER_HOURS)
                df = df[df[TIME_COL] >= cutoff]
        return df.reset_index(drop=True)


class LiveHub:
    """Thread-safe ring buffers keyed by building_id, with optional SQLite persistence and score cache."""

    def __init__(self, scorer: AnomalyScorer | None, store=None):
        self.scorer = scorer
        self.store = store
        self._bufs: dict[int, BuildingBuffer] = {}
        self._cache: dict[int, tuple[float, float, pd.DataFrame]] = {}
        self._seeded_until: dict[int, pd.Timestamp] = {}
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

        if self.store is not None:
            self._hydrate_from_store()

    def _hydrate_from_store(self) -> None:
        rows = self.store.load_all_readings()
        if not rows:
            return
        with self._lock:
            for bid, ts_str, val, upd in rows:
                ts = _norm_ts(ts_str)
                if ts is None:
                    continue
                buf = self._bufs.get(bid)
                if buf is None:
                    buf = BuildingBuffer(points=deque(maxlen=BUFFER_HOURS), updated_at=upd)
                    self._bufs[bid] = buf
                buf.points.append((ts, float("nan") if val is None else float(val)))
                if upd > buf.updated_at:
                    buf.updated_at = upd

    def threshold_for(self, building_id: int) -> tuple[float, str]:
        """Return (threshold, source) honoring any per-asset override in RuntimeStore."""
        if self.store is not None:
            override = self.store.get_threshold(building_id)
            if override is not None:
                return float(override["threshold"]), f"asset_override ({override['method']})"
        base = float(self.scorer.threshold) if self.scorer is not None else 0.5
        return base, "global_model"

    # ------------------------------------------------------------------ ingest
    def ingest(self, records: list[dict]) -> dict:
        accepted = 0
        rejected = 0
        touched: set[int] = set()
        persist_rows: list[tuple[int, str, float | None, float]] = []
        now = time.time()
        with self._lock:
            for r in records:
                bid = r.get(GROUP_COL)
                ts = _norm_ts(r.get(TIME_COL))
                raw_val = r.get(VALUE_COL)
                if isinstance(raw_val, bool):
                    rejected += 1
                    continue
                val = pd.to_numeric(pd.Series([raw_val]), errors="coerce").iloc[0]
                if bid is None or isinstance(bid, bool) or ts is None:
                    rejected += 1
                    continue
                if not pd.isna(val) and not math.isfinite(float(val)):
                    rejected += 1
                    continue
                try:
                    bid = int(bid)
                except (ValueError, TypeError):
                    rejected += 1
                    continue
                buf = self._bufs.get(bid)
                if buf is None:
                    buf = BuildingBuffer(points=deque(maxlen=BUFFER_HOURS), updated_at=now)
                    self._bufs[bid] = buf
                # A null value is a legitimate reading: it is the OUTAGE case.
                fval = float("nan") if pd.isna(val) else float(val)
                buf.points.append((ts, fval))
                buf.updated_at = now
                self._cache.pop(bid, None)
                touched.add(bid)
                persist_rows.append((bid, ts.isoformat(), None if pd.isna(val) else float(val), now))
                accepted += 1
        if self.store is not None and persist_rows:
            self.store.upsert_readings(persist_rows, max_per_building=BUFFER_HOURS)
        return {
            "accepted": accepted,
            "rejected": rejected,
            "buildings": len(touched),
            "n_buildings_tracked": len(self._bufs),
        }

    def seed(self, history: pd.DataFrame) -> int:
        """Preload history (building_id, timestamp, meter_reading); used by /live/{id}/seed."""
        n = 0
        now = time.time()
        persist_rows: list[tuple[int, str, float | None, float]] = []
        with self._lock:
            for bid, sub in history.groupby(GROUP_COL):
                ibid = int(bid)
                buf = self._bufs.setdefault(
                    ibid, BuildingBuffer(points=deque(maxlen=BUFFER_HOURS), updated_at=now)
                )
                for ts, val in zip(sub[TIME_COL], sub[VALUE_COL]):
                    pts = _norm_ts(ts)
                    if pts is None:
                        continue
                    fval = float("nan") if pd.isna(val) else float(val)
                    buf.points.append((pts, fval))
                    persist_rows.append((ibid, pts.isoformat(), None if pd.isna(val) else float(val), now))
                    n += 1
                buf.updated_at = now
                if not sub.empty:
                    last_seeded = _norm_ts(sub[TIME_COL].max())
                    if last_seeded is not None:
                        self._seeded_until[ibid] = last_seeded
                self._cache.pop(ibid, None)
        if self.store is not None and persist_rows:
            self.store.upsert_readings(persist_rows, max_per_building=BUFFER_HOURS)
        return n

    # ------------------------------------------------------------------ read
    def status(self) -> dict:
        with self._lock:
            bufs = {b: buf for b, buf in self._bufs.items()}
        return {
            "n_buildings_tracked": len(bufs),
            "n_points": int(sum(len(b.points) for b in bufs.values())),
            "persistent": self.store is not None,
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "buildings": [
                {
                    "building_id": b,
                    "n_points": len(buf.points),
                    "last": str(max(t for t, _ in buf.points)) if buf.points else None,
                    "updated_at": buf.updated_at,
                }
                for b, buf in sorted(bufs.items())
            ],
        }

    def scored_frame(self, building_id: int) -> tuple[pd.DataFrame, float, str, float] | None:
        """Return (scored_df, threshold, threshold_source, updated_at) using per-building cache."""
        with self._lock:
            buf = self._bufs.get(building_id)
            if buf is None or not buf.points:
                return None
            updated_at = buf.updated_at
            cached = self._cache.get(building_id)
            thr, thr_source = self.threshold_for(building_id)
            if cached is not None and cached[0] == updated_at and cached[1] == thr:
                self.cache_hits += 1
                return cached[2], thr, thr_source, updated_at
            frame = buf.frame()

        if frame.empty:
            return None

        scored = self._score_frame(frame, building_id, threshold=thr)
        with self._lock:
            self._cache[building_id] = (updated_at, thr, scored)
            self.cache_misses += 1

        if self.store is not None and not scored.empty:
            alert_rows = scored[scored["alarm"].isin(["ANOMALY", "OUTAGE"])]
            with self._lock:
                seeded_until = self._seeded_until.get(building_id)
            if seeded_until is not None and not alert_rows.empty:
                alert_rows = alert_rows[alert_rows[TIME_COL] > seeded_until]
            if not alert_rows.empty:
                self.store.upsert_alerts([
                    {
                        "building_id": building_id,
                        "ts": r[TIME_COL].strftime("%Y-%m-%dT%H:%M"),
                        "alarm_type": str(r["alarm"]),
                        "score": None if pd.isna(r["score"]) else float(r["score"]),
                        "threshold": float(thr),
                        "reading": None if pd.isna(r[VALUE_COL]) else float(r[VALUE_COL]),
                    }
                    for r in alert_rows.to_dict("records")
                ])
        return scored, thr, thr_source, updated_at

    def snapshot(
        self, building_id: int, since: str | None = None, limit: int = DEFAULT_LIMIT
    ) -> dict:
        """Return scored points for one building, newest last."""
        thr, thr_source = self.threshold_for(building_id)
        res = self.scored_frame(building_id)
        if res is None:
            return {
                "building_id": building_id,
                "threshold": thr,
                "threshold_source": thr_source,
                "n_points": 0,
                "latest": None,
                "points": [],
            }

        scored, thr, thr_source, updated_at = res
        latest = scored[TIME_COL].max()
        since_ts = _norm_ts(since) if since else None

        out = scored
        if since_ts is not None:
            out = out[out[TIME_COL] >= since_ts]
        if limit and len(out) > limit:
            out = out.tail(limit)

        return {
            "building_id": building_id,
            "threshold": thr,
            "threshold_source": thr_source,
            "model": self.scorer.model_tag if self.scorer else "none",
            "n_points": int(len(scored)),
            "n_returned": int(len(out)),
            "latest": latest.strftime("%Y-%m-%dT%H:%M") if pd.notna(latest) else None,
            "updated_at": updated_at,
            "points": [
                {
                    "t": r[TIME_COL].strftime("%Y-%m-%dT%H:%M"),
                    "v": None if pd.isna(r[VALUE_COL]) else round(float(r[VALUE_COL]), 3),
                    "score": None if pd.isna(r["score"]) else round(float(r["score"]), 5),
                    "alarm": r["alarm"],
                    "flag": int(r["flag"]),
                }
                for r in out.to_dict("records")
            ],
        }

    def _score_frame(
        self, frame: pd.DataFrame, building_id: int, threshold: float | None = None
    ) -> pd.DataFrame:
        assert self.scorer is not None, "scorer is required to score live readings"
        d = frame.copy()
        d[GROUP_COL] = building_id
        feats = build_feature_frame(d)
        if feats.empty:
            return pd.DataFrame(
                {TIME_COL: [], VALUE_COL: [], "score": [], "flag": [], "alarm": []}
            )
        cols = self.scorer.feature_order or feature_columns(feats)
        X = feats.reindex(columns=cols)
        proba = np.asarray(self.scorer.model.predict_proba(X)[:, 1], dtype="float64")
        thr = float(self.scorer.threshold if threshold is None else threshold)

        # OUTAGE hours have no reading and therefore no score; keep them in the tail as OUTAGE.
        present = d.set_index(TIME_COL)[VALUE_COL]
        raw = present.reindex(feats[TIME_COL]).to_numpy()
        missing_mask = pd.isna(raw)

        alarm = np.where(missing_mask, "OUTAGE", np.where(proba >= thr, "ANOMALY", "NORMAL"))
        out = pd.DataFrame(
            {
                TIME_COL: feats[TIME_COL].to_numpy(),
                VALUE_COL: raw,
                "score": np.where(missing_mask, np.nan, proba),
                "flag": (~missing_mask) & (proba >= thr),
                "alarm": alarm,
            }
        )
        return out.sort_values(TIME_COL).reset_index(drop=True)


_HUB: LiveHub | None = None


def get_hub(scorer: AnomalyScorer, store=None) -> LiveHub:
    global _HUB
    if _HUB is None:
        _HUB = LiveHub(scorer, store=store)
    return _HUB
