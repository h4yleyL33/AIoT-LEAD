"""Online data and prediction-score drift detection using PSI and KS test.

Compares an asset's recent operating window (default: last 168 h / 7 days) against its earlier
reference baseline window on both:
  1. Telemetry values (`meter_reading`) -- input / covariate drift.
  2. Anomaly probabilities (`score`)    -- prediction / score drift.

Thresholds follow standard operational PSI conventions:
  PSI < 0.10        -> OK       (stable distribution)
  0.10 <= PSI < 0.25 -> WARNING (moderate shift; review asset / operating mode)
  PSI >= 0.25       -> DRIFT    (significant shift; recalibrate per-asset threshold or retrain)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.utils.config import VALUE_COL

PSI_WARN = 0.10
PSI_DRIFT = 0.25


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-6
) -> float:
    """Compute Population Stability Index (PSI) between reference and current 1D samples."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        # Degenerate constant reference: any shift away from constant value is drift
        return 0.0 if np.allclose(cur, ref[0]) else 1.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi, 0.0)


def _metric_block(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> dict:
    ref_f = ref[np.isfinite(ref)]
    cur_f = cur[np.isfinite(cur)]
    if len(ref_f) < 10 or len(cur_f) < 10:
        return {
            "status": "INSUFFICIENT_DATA",
            "psi": None,
            "ks_statistic": None,
            "ks_pvalue": None,
            "n_baseline": int(len(ref_f)),
            "n_recent": int(len(cur_f)),
        }

    eff_bins = min(bins, max(5, len(cur_f) // 30))
    psi = population_stability_index(ref_f, cur_f, bins=eff_bins)
    ks = ks_2samp(ref_f, cur_f)
    if psi >= PSI_DRIFT and ks.pvalue < 0.05:
        status = "DRIFT"
    elif psi >= PSI_WARN and ks.pvalue < 0.05:
        status = "WARNING"
    else:
        status = "OK"

    return {
        "status": status,
        "psi": round(float(psi), 5),
        "ks_statistic": round(float(ks.statistic), 5),
        "ks_pvalue": round(float(ks.pvalue), 6),
        "baseline_mean": round(float(np.mean(ref_f)), 5),
        "recent_mean": round(float(np.mean(cur_f)), 5),
        "baseline_std": round(float(np.std(ref_f)), 5),
        "recent_std": round(float(np.std(cur_f)), 5),
        "n_baseline": int(len(ref_f)),
        "n_recent": int(len(cur_f)),
    }


def evaluate_asset_drift(
    scored_frame: pd.DataFrame,
    recent_hours: int = 168,
    min_baseline_hours: int = 168,
) -> dict:
    """Evaluate covariate and score drift on a chronologically sorted scored asset frame."""
    n = len(scored_frame)
    if n < recent_hours + min_baseline_hours:
        return {
            "status": "INSUFFICIENT_DATA",
            "recent_hours": int(recent_hours),
            "n_total": int(n),
            "min_required": int(recent_hours + min_baseline_hours),
            "value_drift": None,
            "score_drift": None,
            "recommendation": (
                f"Kumpulkan minimal {recent_hours + min_baseline_hours} jam riwayat "
                "sebelum memantau drift distribusi."
            ),
        }

    baseline = scored_frame.iloc[:-recent_hours]
    recent = scored_frame.iloc[-recent_hours:]

    val_drift = _metric_block(
        baseline[VALUE_COL].to_numpy(dtype=float),
        recent[VALUE_COL].to_numpy(dtype=float),
    )
    score_drift = _metric_block(
        baseline["score"].to_numpy(dtype=float),
        recent["score"].to_numpy(dtype=float),
    )

    order = {"INSUFFICIENT_DATA": 0, "OK": 1, "WARNING": 2, "DRIFT": 3}
    overall = max([val_drift["status"], score_drift["status"]], key=lambda s: order[s])

    if overall == "DRIFT":
        rec = "Pergeseran distribusi signifikan terdeteksi; kalibrasi ulang ambang aset atau jadwalkan retraining."
    elif overall == "WARNING":
        rec = "Pergeseran moderat terdeteksi; pantau tren dan periksa perubahan beban/sensor."
    elif overall == "OK":
        rec = "Distribusi telemetri dan skor stabil terhadap jendela acuan."
    else:
        rec = "Jumlah pembacaan valid (non-OUTAGE) belum mencukupi untuk uji drift."

    return {
        "status": overall,
        "recent_hours": int(recent_hours),
        "n_total": int(n),
        "n_baseline": int(len(baseline)),
        "n_recent": int(len(recent)),
        "thresholds": {"psi_warning": PSI_WARN, "psi_drift": PSI_DRIFT},
        "value_drift": val_drift,
        "score_drift": score_drift,
        "recommendation": rec,
    }
