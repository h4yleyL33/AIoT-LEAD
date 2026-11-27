"""Unit tests for the SIMULATED geothermal auxiliary-equipment generator."""
from __future__ import annotations

import pandas as pd

from src.simulation.geothermal import SimulationConfig, generate


def test_simulation_is_deterministic_under_seed() -> None:
    cfg = SimulationConfig(days=90, seed=42)
    s1, f1 = generate(cfg)
    s2, f2 = generate(cfg)
    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(f1, f2)

    s3, _ = generate(SimulationConfig(days=90, seed=99))
    assert not s1["value"].equals(s3["value"])


def test_simulation_schema_faults_and_simulated_flag() -> None:
    signals, faults = generate(SimulationConfig(days=90, seed=42))

    assert set(signals["equipment"].unique()) == {"pump", "compressor", "bearing", "separator"}
    assert len(signals) == 90 * 24 * 4
    assert signals["simulated"].all()
    assert faults["simulated"].all()
    assert int(faults["duration_h"].sum()) == 252
    assert signals["value"].notna().all()
