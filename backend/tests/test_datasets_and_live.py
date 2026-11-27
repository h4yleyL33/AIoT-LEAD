"""API contract tests for imported datasets (/datasets/*), live tail (/live/*),
and batch input validation.

Uses an isolated temporary directory for datasets so tests never touch data/datasets/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import datasets as ds_store  # noqa: E402
from backend.app.main import app  # noqa: E402
from src.utils.config import MODELS_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "xgb_final.json").exists(),
    reason="model artefact missing; run the training pipeline first",
)


def _sample_csv(n_hours: int = 48, building_id: int = 501, add_duplicate: bool = False) -> str:
    ts = pd.date_range("2026-06-01", periods=n_hours, freq="h")
    lines = ["asset_id,time,kwh"]
    for i, t in enumerate(ts):
        val = "" if i == n_hours - 1 else f"{120.0 + (i % 6) * 5.0:.2f}"
        lines.append(f"{building_id},{t.isoformat()},{val}")
    if add_duplicate:
        lines.append(f"{building_id},{ts[0].isoformat()},125.00")
    return "\n".join(lines) + "\n"


@pytest.fixture
def isolated_client(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    monkeypatch.setattr(ds_store, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(ds_store, "META_FILE", ds_dir / "index.json")
    monkeypatch.setenv("AIOT_RUNTIME_DB", str(tmp_path / "runtime.db"))
    with TestClient(app) as c:
        yield c


def test_datasets_full_lifecycle(isolated_client) -> None:
    c = isolated_client

    # Starts empty
    assert c.get("/datasets").json()["n_datasets"] == 0

    # Import with column aliases and one duplicate row (no bad timestamps)
    csv_text = _sample_csv(n_hours=48, building_id=501, add_duplicate=True)
    r = c.post("/datasets", json={"name": "uji-aset-501", "csv": csv_text})
    assert r.status_code == 201
    body = r.json()
    ds_id = body["dataset"]["dataset_id"]
    assert body["import"]["duplicates_removed"] == 1
    assert body["import"]["dropped_unparseable_timestamps"] == 0
    assert body["dataset"]["n_rows"] == 48
    assert body["dataset"]["n_buildings"] == 1

    # Unscored dataset reports is_scored=False and 409 on series/anomalies
    meta = c.get(f"/datasets/{ds_id}").json()
    assert meta["is_scored"] is False
    assert c.get(f"/datasets/{ds_id}/series").status_code == 409
    assert c.get(f"/datasets/{ds_id}/anomalies").status_code == 409

    # Rename
    renamed = c.patch(f"/datasets/{ds_id}", json={"name": "aset-501-renamed"})
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "aset-501-renamed"

    # Score
    scored = c.post(f"/datasets/{ds_id}/score", json={})
    assert scored.status_code == 200
    sbody = scored.json()
    assert sbody["scored_rows"] == 48
    assert sbody["summary"]["n_outage"] == 1
    assert c.get(f"/datasets/{ds_id}").json()["is_scored"] is True

    # Series & anomalies
    ser = c.get(f"/datasets/{ds_id}/series", params={"building_id": 501, "limit": 100})
    assert ser.status_code == 200
    pts = ser.json()["points"]
    assert len(pts) == 48
    assert pts[-1]["alarm"] == "OUTAGE"
    assert pts[-1]["score"] is None

    anoms = c.get(f"/datasets/{ds_id}/anomalies", params={"building_id": 501})
    assert anoms.status_code == 200
    assert anoms.json()["dataset_id"] == ds_id

    # Delete
    assert c.delete(f"/datasets/{ds_id}").status_code == 200
    assert c.get(f"/datasets/{ds_id}").status_code == 404
    assert c.delete(f"/datasets/{ds_id}").status_code == 404


def test_datasets_rejects_bad_ids_and_traversal(isolated_client) -> None:
    c = isolated_client

    # Non-numeric building_id must be rejected, never silently collapsed into building 0
    bad_id_csv = "building_id,timestamp,meter_reading\npump-A,2026-06-01T00:00:00,10.5\n"
    r = c.post("/datasets", json={"name": "bad-id", "csv": bad_id_csv})
    assert r.status_code == 422
    assert "building_id" in r.json()["detail"]

    # Negative building_id rejected
    neg_id_csv = "building_id,timestamp,meter_reading\n-5,2026-06-01T00:00:00,10.5\n"
    assert c.post("/datasets", json={"name": "neg-id", "csv": neg_id_csv}).status_code == 422

    # Header-only CSV rejected
    assert c.post("/datasets", json={"name": "empty", "csv": "building_id,timestamp,meter_reading\n"}).status_code == 422

    # Invalid / traversal-like dataset_id returns 404
    assert c.get("/datasets/..index").status_code == 404
    assert c.delete("/datasets/not-a-valid-id").status_code == 404


def test_live_ingest_snapshot_and_seed(isolated_client) -> None:
    c = isolated_client

    # Clean initial live hub
    st = c.get("/live/status").json()
    assert st["n_buildings_tracked"] == 0
    assert c.get("/live/777").status_code == 404

    # Ingest 30 hourly points (including one OUTAGE null and one out-of-order older point)
    ts = pd.date_range("2026-11-18T00:00:00", periods=30, freq="h")
    records = [
        {"building_id": 777, "timestamp": t.isoformat(), "meter_reading": None if i == 29 else 100.0 + i}
        for i, t in enumerate(ts[1:], start=1)
    ]
    # Append earliest timestamp last to verify chronological `last` in /live/status
    records.append({"building_id": 777, "timestamp": ts[0].isoformat(), "meter_reading": 99.0})
    # Also include an invalid timestamp to verify partial rejection counting
    records.append({"building_id": 777, "timestamp": "not-a-timestamp", "meter_reading": 10.0})

    res = c.post("/live/ingest", json={"records": records})
    assert res.status_code == 200
    body = res.json()
    assert body["accepted"] == 30
    assert body["rejected"] == 1
    assert body["buffer"]["buildings"][0]["last"] == str(ts[-1])

    # Snapshot + incremental `since`
    snap = c.get("/live/777", params={"limit": 100})
    assert snap.status_code == 200
    sdata = snap.json()
    assert sdata["n_points"] == 30
    assert sdata["points"][-1]["alarm"] == "OUTAGE"

    inc = c.get("/live/777", params={"since": ts[-3].isoformat(), "limit": 100})
    assert inc.status_code == 200
    assert inc.json()["n_returned"] == 3

    # Seed from held-out building
    bid = c.get("/buildings").json()["buildings"][0]["building_id"]
    seeded = c.post(f"/live/{bid}/seed")
    assert seeded.status_code == 200
    assert seeded.json()["seeded_points"] > 0
    assert c.post("/live/999999/seed").status_code == 404


def test_batch_rejects_invalid_timestamp_with_422(isolated_client) -> None:
    r = isolated_client.post(
        "/batch",
        json={"records": [{"building_id": 1, "timestamp": "not-a-date", "meter_reading": 12.0}]},
    )
    assert r.status_code == 422
