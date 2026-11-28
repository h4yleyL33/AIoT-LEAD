"""Integration tests for AIoT production upgrades:
- SQLite persistence across server restarts + cached scoring in LiveHub
- Per-asset threshold overrides & unsupervised quantile calibration
- Online PSI/KS drift endpoint
- Alert lifecycle (OPEN -> ACKNOWLEDGED -> RESOLVED)
- Optional AIOT_API_KEY authentication middleware
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import STATE, app  # noqa: E402
from src.utils.config import MODELS_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "xgb_final.json").exists(),
    reason="model artefact missing; run the training pipeline first",
)


def _hourly_records(building_id: int, n: int = 400, shift_last: float = 0.0) -> list[dict]:
    rng = np.random.default_rng(123)
    ts = pd.date_range("2026-05-01T00:00:00", periods=n, freq="h")
    vals = 150.0 + 15.0 * np.sin(2 * np.pi * np.arange(n) / 24.0) + rng.normal(0, 2.0, n)
    if shift_last:
        vals[-168:] += shift_last
    recs = [
        {"building_id": building_id, "timestamp": t.isoformat(), "meter_reading": round(float(v), 3)}
        for t, v in zip(ts, vals)
    ]
    # Inject one OUTAGE so an alert is guaranteed to be generated
    recs[-2]["meter_reading"] = None
    return recs


def test_sqlite_persistence_and_cached_scoring(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "aiot_runtime.db"
    monkeypatch.setenv("AIOT_RUNTIME_DB", str(db_path))

    recs = _hourly_records(building_id=808, n=60)
    with TestClient(app) as c1:
        assert c1.post("/live/ingest", json={"records": recs}).status_code == 200
        snap1 = c1.get("/live/808", params={"limit": 100})
        assert snap1.status_code == 200
        assert snap1.json()["n_points"] == 60
        misses_after_first = STATE["hub"].cache_misses
        hits_before = STATE["hub"].cache_hits

        # Second identical poll must be served from cache without recomputing
        snap2 = c1.get("/live/808", params={"limit": 100})
        assert snap2.status_code == 200
        assert STATE["hub"].cache_hits == hits_before + 1
        assert STATE["hub"].cache_misses == misses_after_first

    # Restart app pointing at the same SQLite DB: readings and alerts must survive!
    with TestClient(app) as c2:
        st = c2.get("/live/status").json()
        assert st["persistent"] is True
        assert st["n_buildings_tracked"] == 1
        assert st["buildings"][0]["building_id"] == 808
        assert st["buildings"][0]["n_points"] == 60

        alerts = c2.get("/alerts", params={"building_id": 808, "alarm_type": "OUTAGE"}).json()
        assert alerts["n_alerts"] >= 1
        aid = alerts["alerts"][0]["id"]
        assert alerts["alerts"][0]["status"] == "OPEN"

        # Acknowledge -> Resolve alert lifecycle
        ack = c2.post(f"/alerts/{aid}/ack", json={"note": "checked sensor cable"})
        assert ack.status_code == 200
        assert ack.json()["alert"]["status"] == "ACKNOWLEDGED"
        assert ack.json()["alert"]["note"] == "checked sensor cable"

        res = c2.post(f"/alerts/{aid}/resolve", json={"note": "sensor restored"})
        assert res.status_code == 200
        assert res.json()["alert"]["status"] == "RESOLVED"


def test_per_asset_calibration_and_drift_endpoints(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AIOT_RUNTIME_DB", str(tmp_path / "aiot_runtime.db"))
    recs = _hourly_records(building_id=909, n=400, shift_last=90.0)

    with TestClient(app) as c:
        assert c.post("/live/ingest", json={"records": recs}).status_code == 200

        # Online drift detection should flag the +90 kWh shift in the last 168h
        drift = c.get("/live/909/drift", params={"recent_hours": 168, "min_baseline_hours": 168})
        assert drift.status_code == 200
        dbody = drift.json()
        assert dbody["status"] == "DRIFT"
        assert dbody["value_drift"]["psi"] >= 0.25

        # Unsupervised quantile calibration on live buffer
        cal = c.post("/assets/909/calibrate", json={"mode": "quantile", "target_alert_rate": 0.02, "apply": True})
        assert cal.status_code == 200
        cbody = cal.json()
        assert cbody["applied"] is True
        custom_thr = cbody["calibration"]["threshold"]

        # Verify threshold endpoint and live snapshot reflect the asset override
        thr_resp = c.get("/assets/909/threshold").json()
        assert thr_resp["threshold"] == pytest.approx(custom_thr)
        assert thr_resp["source"].startswith("asset_override")

        snap = c.get("/live/909", params={"limit": 50}).json()
        assert snap["threshold"] == pytest.approx(custom_thr)
        assert snap["threshold_source"].startswith("asset_override")

        # Delete override -> falls back to global threshold
        rem = c.delete("/assets/909/threshold").json()
        assert rem["removed"] is True
        assert c.get("/assets/909/threshold").json()["source"] == "global_model"


def test_optional_api_key_middleware(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AIOT_RUNTIME_DB", str(tmp_path / "aiot_runtime.db"))
    monkeypatch.setenv("AIOT_API_KEY", "secret-lab-key-123")

    with TestClient(app) as c:
        # /health stays accessible for liveness probes
        assert c.get("/health").status_code == 200
        # Protected endpoints reject missing or wrong key
        assert c.get("/alerts").status_code == 401
        assert c.get("/alerts", headers={"X-API-Key": "wrong"}).status_code == 401
        # Valid X-API-Key or Bearer token succeeds
        assert c.get("/alerts", headers={"X-API-Key": "secret-lab-key-123"}).status_code == 200
        assert c.get("/alerts", headers={"Authorization": "Bearer secret-lab-key-123"}).status_code == 200


def test_p0_reference_calibration_strided_guard_and_simulate_sync(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AIOT_RUNTIME_DB", str(tmp_path / "aiot_runtime.db"))
    with TestClient(app) as c:
        # Security headers on dashboard root
        root = c.get("/")
        assert root.status_code == 200
        assert root.headers.get("x-content-type-options") == "nosniff"
        assert root.headers.get("x-frame-options") == "DENY"
        assert "content-security-policy" in root.headers

        # /simulate returns full-resolution backend calibrated_detection matching published numbers
        sim = c.get("/simulate", params={"equipment": "pump", "limit": 900}).json()
        cal_det = sim["calibrated_detection"]
        assert cal_det["calibration_window_hours"] == [24, 336]
        assert cal_det["fault_hours"] == 36
        assert cal_det["fault_hours_flagged"] == 13

        # Full-resolution reference calibration works for both quantile and fbeta
        bid = c.get("/buildings").json()["buildings"][0]["building_id"]
        cal_q = c.post(f"/assets/{bid}/calibrate", json={"mode": "quantile", "source": "reference", "apply": True})
        assert cal_q.status_code == 200
        assert cal_q.json()["calibration"]["n_samples"] > 5000
        q_thr = cal_q.json()["calibration"]["threshold"]

        # /buildings/{id}/series must reflect the active RuntimeStore threshold override
        ser = c.get(f"/buildings/{bid}/series", params={"limit": 300}).json()
        assert ser["threshold"] == pytest.approx(q_thr)
        assert ser["threshold_source"].startswith("asset_override")
        assert ser["strided"] is True

        # Strided history passed manually into /calibrate must be rejected with 422
        strided_hist = [{"timestamp": p["t"], "meter_reading": p["v"]} for p in ser["points"][:40]]
        bad_cal = c.post(f"/assets/{bid}/calibrate", json={"mode": "quantile", "history": strided_hist})
        assert bad_cal.status_code == 422

        # /score rejects multi-year sparse histories (OOM guard)
        wide_hist = [
            {"timestamp": f"2016-01-01T{i:02d}:00:00", "meter_reading": 100.0} for i in range(23)
        ] + [{"timestamp": "2026-11-28T00:00:00", "meter_reading": 100.0}]
        assert c.post("/score", json={"building_id": bid, "history": wide_hist}).status_code == 422

        # Seeded historical rows must not flood operational alerts, and a 2026 jump must stay bounded
        assert c.post(f"/live/{bid}/seed").status_code == 200
        assert c.get(f"/live/{bid}", params={"limit": 50}).status_code == 200
        assert c.get("/alerts", params={"building_id": bid}).json()["n_alerts"] == 0
        assert c.post(
            "/live/ingest",
            json={"records": [{"building_id": bid, "timestamp": "2026-11-28T12:00:00Z", "meter_reading": None}]},
        ).status_code == 200
        snap = c.get(f"/live/{bid}", params={"limit": 50})
        assert snap.status_code == 200
        assert snap.json()["n_points"] == 1
        assert c.get("/alerts", params={"building_id": bid, "alarm_type": "OUTAGE"}).json()["n_alerts"] == 1
