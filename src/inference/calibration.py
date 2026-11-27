"""Per-asset operating threshold calibration.

Addresses the core empirical finding of this study: a probability threshold calibrated on one
asset population (e.g. commercial buildings) does not transfer to a different asset class or
operating regime, even when ranking quality (ROC-AUC) is high.

Two modes are supported:
1. Unsupervised quantile calibration (`calibrate_quantile_threshold`):
   Requires ZERO fault labels. Sets the threshold to the (1 - target_alert_rate) quantile of
   the asset's baseline normal scores, bounding the expected false-alarm budget.
2. Supervised F-beta calibration (`calibrate_supervised_threshold`):
   Uses labeled history when available, maximizing F-beta (default beta=2.0).
"""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import select_threshold


def calibrate_quantile_threshold(
    scores: np.ndarray | list[float],
    target_alert_rate: float = 0.02,
    min_samples: int = 24,
) -> dict:
    """Choose a per-asset threshold from unlabeled baseline scores."""
    if not (0.0005 <= target_alert_rate <= 0.5):
        raise ValueError("target_alert_rate must be between 0.0005 and 0.5")

    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < min_samples:
        raise ValueError(
            f"need at least {min_samples} finite baseline scores for calibration (got {len(arr)})"
        )

    q = float(np.quantile(arr, 1.0 - target_alert_rate))
    # Guard against degenerate zero threshold while preserving probability range [0, 1]
    thr = float(np.clip(q, 1e-6, 1.0))
    return {
        "threshold": round(thr, 6),
        "method": "quantile",
        "target_alert_rate": float(target_alert_rate),
        "n_samples": int(len(arr)),
        "score_median": round(float(np.median(arr)), 6),
        "score_p95": round(float(np.quantile(arr, 0.95)), 6),
        "score_p99": round(float(np.quantile(arr, 0.99)), 6),
        "expected_alert_rate": round(float(np.mean(arr >= thr)), 6),
    }


def calibrate_supervised_threshold(
    y_true: np.ndarray | list[int],
    scores: np.ndarray | list[float],
    beta: float = 2.0,
    min_samples: int = 24,
) -> dict:
    """Choose a per-asset threshold from labeled history by maximizing F-beta."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(s) < min_samples:
        raise ValueError(f"need at least {min_samples} finite labeled rows (got {len(s)})")
    if y.min() == y.max():
        raise ValueError("supervised calibration requires both normal (0) and anomaly (1) labels")

    res = select_threshold(y, s, beta=beta)
    return {
        "threshold": round(float(res["threshold"]), 6),
        "method": f"supervised_f{beta:g}",
        "n_samples": int(len(s)),
        "n_positive": int(y.sum()),
        "fbeta": round(float(res["fbeta"]), 6),
        "precision": round(float(res["precision"]), 6),
        "recall": round(float(res["recall"]), 6),
    }
