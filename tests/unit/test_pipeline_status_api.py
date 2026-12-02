from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from monitoring.pipeline_status import SOURCE, LocalStatusReader

STATUS_KEYS = {
    "status",
    "counts",
    "last_event_timestamp",
    "error_count",
    "source",
    "generated_at",
    "message",
}


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(
        model_dir=tmp_path / "model",
        application_data_path=tmp_path / "applications.csv",
        log_level="CRITICAL",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _lake(tmp_path: Path) -> Path:
    lake = tmp_path / "lake"
    raw = lake / "raw/date=2026-11-11/event.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(
        json.dumps({"event_timestamp": "2026-11-11T10:15:30Z"}), encoding="utf-8"
    )
    return lake


def test_pipeline_status_contract_when_available(
    client: TestClient, tmp_path: Path
) -> None:
    client.app.state.container.pipeline_status_reader = LocalStatusReader(
        _lake(tmp_path)
    )

    response = client.get("/pipeline/status")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == STATUS_KEYS
    assert payload["status"] == "available"
    assert payload["counts"] == {"raw": 1, "processed": 0, "rejected": 0, "predictions": 0}
    assert payload["last_event_timestamp"] == "2026-11-11T10:15:30Z"
    assert payload["error_count"] == 0
    assert payload["source"] == SOURCE
    assert payload["generated_at"]
    assert payload["message"]


def test_pipeline_status_contract_when_unavailable(
    client: TestClient, tmp_path: Path
) -> None:
    client.app.state.container.pipeline_status_reader = LocalStatusReader(
        tmp_path / "missing"
    )

    response = client.get("/pipeline/status")

    assert response.status_code == 503
    payload = response.json()
    assert set(payload) == STATUS_KEYS
    assert payload["status"] == "unavailable"
    assert payload["counts"] == {"raw": None, "processed": None, "rejected": None, "predictions": None}
    assert payload["last_event_timestamp"] is None
    assert payload["error_count"] is None
    assert payload["source"] == SOURCE
    assert payload["generated_at"]
    assert payload["message"]


def test_pipeline_status_is_in_openapi(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/pipeline/status" in paths
    assert "get" in paths["/pipeline/status"]
