"""SQLite WAL runtime persistence for live telemetry, per-asset thresholds, and alerts.

Provides a lightweight, zero-dependency durable layer for local/edge AIoT deployments:
- `live_readings`: survives server restarts, automatically pruned to `max_per_building` hours.
- `asset_thresholds`: per-asset calibrated thresholds overriding the global model threshold.
- `alerts`: deduplicated alert lifecycle (`OPEN` -> `ACKNOWLEDGED` -> `RESOLVED`).

Designed behind a small repository interface so production deployments can later swap SQLite
for PostgreSQL/TimescaleDB without changing API or scoring code.
"""
from __future__ import annotations

import math
import sqlite3
import threading
import time
from pathlib import Path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS live_readings (
    building_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    meter_reading REAL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (building_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_live_readings_building_ts
    ON live_readings(building_id, ts);

CREATE TABLE IF NOT EXISTS asset_thresholds (
    building_id INTEGER PRIMARY KEY,
    threshold REAL NOT NULL,
    method TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    alarm_type TEXT NOT NULL,
    score REAL,
    threshold REAL,
    reading REAL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(building_id, ts, alarm_type)
);
CREATE INDEX IF NOT EXISTS idx_alerts_status_ts
    ON alerts(status, ts DESC);
"""


class RuntimeStore:
    """Thread-safe SQLite WAL store for live AIoT runtime state."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------------ live readings
    def upsert_readings(
        self,
        rows: list[tuple[int, str, float | None, float]],
        max_per_building: int = 2200,
    ) -> None:
        if not rows:
            return
        cleaned = [
            (int(b), str(ts), None if (v is None or not math.isfinite(float(v))) else float(v), float(u))
            for b, ts, v, u in rows
        ]
        buildings = {r[0] for r in cleaned}
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO live_readings (building_id, ts, meter_reading, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(building_id, ts) DO UPDATE SET
                    meter_reading = excluded.meter_reading,
                    updated_at = excluded.updated_at
                """,
                cleaned,
            )
            for bid in buildings:
                self._conn.execute(
                    """
                    DELETE FROM live_readings
                    WHERE building_id = ?
                      AND ts NOT IN (
                          SELECT ts FROM live_readings
                          WHERE building_id = ?
                          ORDER BY ts DESC
                          LIMIT ?
                      )
                    """,
                    (bid, bid, int(max_per_building)),
                )
            self._conn.commit()

    def load_all_readings(self) -> list[tuple[int, str, float | None, float]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT building_id, ts, meter_reading, updated_at FROM live_readings ORDER BY building_id, ts"
            )
            return [(int(r["building_id"]), str(r["ts"]), r["meter_reading"], float(r["updated_at"])) for r in cur.fetchall()]

    # ------------------------------------------------------------------ per-asset thresholds
    def set_threshold(self, building_id: int, threshold: float, method: str = "manual", notes: str = "") -> dict:
        if not (0.0 < float(threshold) <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO asset_thresholds (building_id, threshold, method, notes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(building_id) DO UPDATE SET
                    threshold = excluded.threshold,
                    method = excluded.method,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (int(building_id), float(threshold), str(method), str(notes)[:500], now),
            )
            self._conn.commit()
        return self.get_threshold(building_id)  # type: ignore[return-value]

    def get_threshold(self, building_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT building_id, threshold, method, notes, updated_at FROM asset_thresholds WHERE building_id = ?",
                (int(building_id),),
            ).fetchone()
            return dict(row) if row else None

    def list_thresholds(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT building_id, threshold, method, notes, updated_at FROM asset_thresholds ORDER BY building_id"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_threshold(self, building_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM asset_thresholds WHERE building_id = ?", (int(building_id),)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ alerts
    def upsert_alerts(self, items: list[dict]) -> int:
        """Insert newly detected ANOMALY/OUTAGE alerts without duplicating existing ones."""
        if not items:
            return 0
        now = time.time()
        rows = []
        for it in items:
            score = it.get("score")
            reading = it.get("reading")
            rows.append((
                int(it["building_id"]),
                str(it["ts"]),
                str(it["alarm_type"]),
                None if (score is None or not math.isfinite(float(score))) else float(score),
                float(it["threshold"]),
                None if (reading is None or not math.isfinite(float(reading))) else float(reading),
                now,
                now,
            ))
        with self._lock:
            before = self._conn.total_changes
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO alerts
                    (building_id, ts, alarm_type, score, threshold, reading, status, note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'OPEN', '', ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            return int(self._conn.total_changes - before)

    def list_alerts(
        self,
        status: str | None = None,
        building_id: int | None = None,
        alarm_type: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses, params = [], []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if building_id is not None:
            clauses.append("building_id = ?")
            params.append(int(building_id))
        if alarm_type is not None:
            clauses.append("alarm_type = ?")
            params.append(alarm_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, building_id, ts, alarm_type, score, threshold, reading,
                       status, note, created_at, updated_at
                FROM alerts
                {where}
                ORDER BY ts DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def update_alert_status(self, alert_id: int, status: str, note: str | None = None) -> dict | None:
        if status not in {"OPEN", "ACKNOWLEDGED", "RESOLVED"}:
            raise ValueError(f"invalid alert status: {status}")
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT id, note FROM alerts WHERE id = ?", (int(alert_id),)).fetchone()
            if not row:
                return None
            new_note = row["note"] if note is None else str(note)[:500]
            self._conn.execute(
                "UPDATE alerts SET status = ?, note = ?, updated_at = ? WHERE id = ?",
                (status, new_note, now, int(alert_id)),
            )
            self._conn.commit()
            updated = self._conn.execute(
                """
                SELECT id, building_id, ts, alarm_type, score, threshold, reading,
                       status, note, created_at, updated_at
                FROM alerts WHERE id = ?
                """,
                (int(alert_id),),
            ).fetchone()
            return dict(updated) if updated else None
