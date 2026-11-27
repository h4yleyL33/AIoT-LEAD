"""Unit tests for per-asset threshold calibration and online PSI/KS drift detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference.calibration import (
    calibrate_quantile_threshold,
    calibrate_supervised_threshold,
)
from src.monitoring.drift import evaluate_asset_drift, population_stability_index


def test_quantile_calibration_bounds_alert_rate() -> None:
    rng = np.random.default_rng(7)
    scores = rng.uniform(0.0, 0.01, size=500)
    cal = calibrate_quantile_threshold(scores, target_alert_rate=0.02)
    assert cal["method"] == "quantile"
    assert 0.009 < cal["threshold"] < 0.01
    assert cal["expected_alert_rate"] == pytest.approx(0.02, abs=0.005)


def test_quantile_calibration_rejects_short_history() -> None:
    with pytest.raises(ValueError, match="at least 24"):
        calibrate_quantile_threshold([0.01] * 10)


def test_supervised_calibration_separates_classes() -> None:
    y = np.array([0] * 90 + [1] * 10)
    s = np.concatenate([np.linspace(0.001, 0.05, 90), np.linspace(0.2, 0.9, 10)])
    cal = calibrate_supervised_threshold(y, s, beta=2.0)
    assert 0.05 <= cal["threshold"] <= 0.25
    assert cal["recall"] == pytest.approx(1.0)


def test_psi_low_for_identical_distribution_and_high_for_shifted() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(100.0, 5.0, size=500)
    same = rng.normal(100.0, 5.0, size=500)
    shifted = rng.normal(125.0, 5.0, size=500)
    assert population_stability_index(ref, same) < 0.10
    assert population_stability_index(ref, shifted) > 0.25


def test_evaluate_asset_drift_detects_shift_and_short_history() -> None:
    ts_short = pd.date_range("2026-01-01", periods=100, freq="h")
    short_df = pd.DataFrame({"timestamp": ts_short, "meter_reading": 100.0, "score": 0.01})
    assert evaluate_asset_drift(short_df, recent_hours=168, min_baseline_hours=168)["status"] == "INSUFFICIENT_DATA"

    rng = np.random.default_rng(12)
    n = 600
    ts = pd.date_range("2026-01-01", periods=n, freq="h")
    stable = pd.DataFrame({
        "timestamp": ts,
        "meter_reading": rng.normal(200.0, 10.0, size=n),
        "score": rng.uniform(0.001, 0.01, size=n),
    })
    assert evaluate_asset_drift(stable, recent_hours=168, min_baseline_hours=168)["status"] == "OK"

    drifted = stable.copy()
    drifted.loc[n - 168 :, "meter_reading"] += 80.0
    drifted.loc[n - 168 :, "score"] += 0.25
    rep = evaluate_asset_drift(drifted, recent_hours=168, min_baseline_hours=168)
    assert rep["status"] == "DRIFT"
    assert rep["value_drift"]["psi"] >= 0.25
    assert rep["score_drift"]["psi"] >= 0.25
