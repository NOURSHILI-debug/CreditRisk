"""Tests for the two-model API, stored predictions, scorer and local runner.

All fixtures are synthetic and written to tmp_path, so these tests run in CI
without model artifacts, data files, AWS or torch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.comparison import build_comparison_payload
from api.config import Settings
from api.main import create_app
from inference.lstm_scores import (
    REASON_NO_HISTORY,
    REASON_NOT_SCORED,
    LSTMScoreStore,
)
from inference.prediction_scorer import score_new_events
from ingestion import kafka_producer as kp
from ingestion.event_validator import validate_event
from lambda_processing.handler import _write_parquet_bytes, payload_sha256
from lambda_processing.local_runner import process_local_lake
from monitoring.pipeline_status import LocalStatusReader, build_status
from storage.prediction_store import (
    SIMULATED_LABEL,
    LocalPredictionStore,
    existing_event_ids,
    prediction_key,
)

SCORED_ID = 200001
NO_HISTORY_ID = 200002
TRAIN_ID = 200003


def _lstm_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "lstm"
    (directory / "cache").mkdir(parents=True)
    pd.DataFrame(
        {
            "SK_ID_CURR": [SCORED_ID, 200004],
            "y_true": [1, 0],
            "probability": [0.66, 0.12],
            "prediction": [1, 0],
        }
    ).to_csv(directory / "test_predictions.csv", index=False)
    (directory / "model_metadata.json").write_text(
        json.dumps(
            {
                "model_name": "LSTM",
                "model_version": "local-v1",
                "threshold": 0.5700000000000001,
                "sequence_length": 64,
            }
        ),
        encoding="utf-8",
    )
    np.save(directory / "cache" / "test_no_history_ids.npy", np.asarray([NO_HISTORY_ID]))
    return directory


def _comparison_artifact() -> dict:
    model = {
        "model_name": "XGBoost",
        "model_version": "v",
        "threshold": 0.5,
        "n_samples": 10,
        "roc_auc": 0.75,
        "pr_auc": 0.24,
        "precision": 0.2,
        "recall": 0.6,
        "f1": 0.3,
        "brier_score": 0.16,
    }
    lstm = {**model, "model_name": "LSTM", "roc_auc": 0.63, "pr_auc": 0.15, "brier_score": 0.23}
    return {
        "artifact_version": "1.0",
        "generated_at": "2026-11-30T06:11:01Z",
        "seed": 42,
        "models": {"XGBoost": {"model_name": "XGBoost"}, "LSTM": {"model_name": "LSTM"}},
        "metrics": {"history_only": {"population": {"n_samples": 10}, "models": {"XGBoost": model, "LSTM": lstm}}},
        "bootstrap": {
            "population": "history_only",
            "n_samples": 10,
            "metrics": {
                "roc_auc": {
                    "XGBoost": {"point": 0.75, "ci_low": 0.74, "ci_high": 0.76},
                    "LSTM": {"point": 0.63, "ci_low": 0.62, "ci_high": 0.64},
                    "XGBoost_minus_LSTM": {"point": 0.12, "ci_low": 0.11, "ci_high": 0.13, "significant": True},
                },
                "brier_score": {
                    "XGBoost": {"point": 0.16},
                    "LSTM": {"point": 0.23},
                    "XGBoost_minus_LSTM": {"point": -0.07, "ci_low": -0.08, "ci_high": -0.06, "significant": True},
                },
            },
        },
        "sanity_checks": {"source": {"path": "C:\\Users\\someone\\secret\\file.csv"}},
        "artifacts": {"x": {"path": "C:\\Users\\someone\\models\\x.csv"}},
        "limitations": ["Different input data."],
    }


# --------------------------------------------------------------------------
# LSTM score store
# --------------------------------------------------------------------------


def test_lstm_store_statuses_and_reasons(tmp_path: Path) -> None:
    store = LSTMScoreStore.load(_lstm_dir(tmp_path))
    assert store.available
    assert store.threshold == 0.57

    scored = store.lookup(SCORED_ID)
    assert scored["status"] == "available"
    assert scored["probability"] == pytest.approx(0.66)
    assert scored["risk_level"] == "HIGH"

    no_history = store.lookup(NO_HISTORY_ID)
    assert no_history["status"] == "no_prediction"
    assert no_history["reason"] == REASON_NO_HISTORY
    assert no_history["probability"] is None

    not_scored = store.lookup(TRAIN_ID)
    assert not_scored["status"] == "no_prediction"
    assert not_scored["reason"] == REASON_NOT_SCORED


def test_lstm_store_never_exposes_outcome_label(tmp_path: Path) -> None:
    store = LSTMScoreStore.load(_lstm_dir(tmp_path))
    for identifier in (SCORED_ID, NO_HISTORY_ID, TRAIN_ID):
        payload = json.dumps(store.lookup(identifier))
        assert "y_true" not in payload
        assert "TARGET" not in payload


def test_lstm_store_missing_artifact_is_unavailable(tmp_path: Path) -> None:
    store = LSTMScoreStore.load(tmp_path / "missing")
    assert not store.available
    assert store.lookup(SCORED_ID)["status"] == "model_unavailable"


# --------------------------------------------------------------------------
# Comparison payload
# --------------------------------------------------------------------------


def test_comparison_payload_is_path_free_and_reports_winner() -> None:
    payload = build_comparison_payload(_comparison_artifact())
    serialized = json.dumps(payload)
    assert "C:\\\\Users" not in serialized
    assert "sanity_checks" not in payload
    rows = {row["metric"]: row for row in payload["bootstrap"]["metrics"]}
    assert rows["roc_auc"]["better_model"] == "XGBoost"
    # lower Brier is better, so a negative XGBoost-minus-LSTM favours XGBoost
    assert rows["brier_score"]["better_model"] == "XGBoost"
    assert payload["bootstrap_wins"] == {
        "XGBoost": 2,
        "LSTM": 0,
        "total": 2,
        "all_significant": True,
    }
    xgb = payload["metrics"]["history_only"]["models"]["XGBoost"]
    assert xgb["metrics"]["roc_auc"] == 0.75


# --------------------------------------------------------------------------
# API: model parameter, comparison, stored predictions
# --------------------------------------------------------------------------


@pytest.fixture()
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CREDIT_RISK_BUCKET", raising=False)
    applications = tmp_path / "applications.csv"
    pd.DataFrame(
        {"SK_ID_CURR": [SCORED_ID, NO_HISTORY_ID, TRAIN_ID], "AMT_CREDIT": [1.0, 2.0, 3.0]}
    ).to_csv(applications, index=False)
    comparison = tmp_path / "comparison_results.json"
    comparison.write_text(json.dumps(_comparison_artifact()), encoding="utf-8")
    settings = Settings(
        model_dir=tmp_path / "no-model",
        application_data_path=applications,
        log_level="CRITICAL",
        lstm_dir=_lstm_dir(tmp_path),
        comparison_path=comparison,
    )
    with TestClient(create_app(settings)) as client:
        client.app.state.container.prediction_store = LocalPredictionStore(tmp_path / "lake")
        client.app.state.container.pipeline_status_reader = LocalStatusReader(tmp_path / "lake")
        yield client


def test_lstm_prediction_endpoint_serves_saved_score(api: TestClient) -> None:
    response = api.get(f"/applications/{SCORED_ID}/prediction", params={"model": "lstm"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "available"
    assert payload["model_name"] == "LSTM"
    assert payload["probability"] == pytest.approx(0.66)
    assert payload["threshold"] == 0.57
    assert payload["source"].startswith("batch_scores")
    assert "y_true" not in response.text


def test_lstm_no_history_returns_no_prediction_with_reason(api: TestClient) -> None:
    response = api.get(f"/applications/{NO_HISTORY_ID}/prediction", params={"model": "lstm"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "no_prediction"
    assert payload["reason"] == REASON_NO_HISTORY
    assert payload["probability"] is None
    # the XGBoost fallback is attempted; without model artifacts it is absent
    assert payload["fallback"] is None


def test_lstm_unknown_application_is_404(api: TestClient) -> None:
    response = api.get("/applications/999999/prediction", params={"model": "lstm"})
    assert response.status_code == 404


def test_lstm_rejects_feature_payloads_and_unknown_models(api: TestClient) -> None:
    response = api.post(
        "/predict", params={"model": "lstm"}, json={"features": {"AMT_CREDIT": 1.0}}
    )
    assert response.status_code == 422
    assert api.get(f"/applications/{SCORED_ID}/prediction", params={"model": "gbm"}).status_code == 422


def test_models_comparison_endpoint(api: TestClient) -> None:
    response = api.get("/models/comparison")
    assert response.status_code == 200
    payload = response.json()
    assert payload["primary_population"] == "history_only"
    assert payload["lstm_serving"]["scored_applicants"] == 2
    assert "C:\\\\Users" not in response.text


def test_models_comparison_missing_artifact_is_503(tmp_path: Path) -> None:
    settings = Settings(
        model_dir=tmp_path / "m",
        application_data_path=tmp_path / "a.csv",
        log_level="CRITICAL",
        comparison_path=tmp_path / "missing.json",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/models/comparison").status_code == 503


# --------------------------------------------------------------------------
# Scorer, stored predictions, pipeline status
# --------------------------------------------------------------------------


def _processed_event(lake: Path, event_id: str, application_id: int) -> None:
    event = {
        "event_id": event_id,
        "event_timestamp": "2026-11-11T10:15:30Z",
        "schema_version": "schema-v1",
        "SK_ID_CURR": application_id,
    }
    path = lake / f"processed/date=2026-11-11/{event_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_write_parquet_bytes(event, payload_sha256(event)))


def _fake_score(application_id: int) -> list[dict]:
    return [
        {
            "application_id": application_id,
            "prediction_timestamp": "2026-12-02T10:00:00+00:00",
            "default_risk_probability": 0.42,
            "model_name": "XGBoost",
            "model_version": "baseline-v2-local",
            "status": "available",
            "risk_level": "MEDIUM",
        },
        {
            "application_id": application_id,
            "prediction_timestamp": "2026-12-02T10:00:00+00:00",
            "default_risk_probability": None,
            "model_name": "LSTM",
            "model_version": "local-v1",
            "status": "no_prediction",
            "reason": REASON_NO_HISTORY,
        },
    ]


def test_scorer_is_idempotent_and_writes_contract_fields(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    _processed_event(lake, "evt-1", SCORED_ID)
    _processed_event(lake, "evt-2", NO_HISTORY_ID)
    reader = LocalStatusReader(lake)
    store = LocalPredictionStore(lake)

    first = score_new_events(reader, store, _fake_score)
    assert first["scored"] == 2 and first["failed"] == 0
    second = score_new_events(reader, store, _fake_score)
    assert second["scored"] == 0 and second["skipped_existing"] == 2
    assert existing_event_ids(store) == {"evt-1", "evt-2"}

    document = json.loads(store.read(prediction_key("2026-11-11", "evt-1")))
    assert document["label"] == SIMULATED_LABEL
    for record in document["predictions"]:
        for field in (
            "application_id",
            "prediction_timestamp",
            "default_risk_probability",
            "model_name",
            "model_version",
            "status",
        ):
            assert field in record
    assert "TARGET" not in json.dumps(document)

    status = build_status(reader)
    assert status["counts"]["predictions"] == 2
    assert status["counts"]["processed"] == 2


def test_stored_predictions_endpoint(api: TestClient, tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    _processed_event(lake, "evt-9", SCORED_ID)
    score_new_events(LocalStatusReader(lake), LocalPredictionStore(lake), _fake_score)

    response = api.get("/predictions", params={"model": "lstm"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] == SIMULATED_LABEL
    assert payload["event_count"] == 1
    assert [item["model_name"] for item in payload["items"]] == ["LSTM"]
    assert payload["items"][0]["status"] == "no_prediction"

    status = api.get("/pipeline/status").json()
    assert status["counts"]["predictions"] == 1


def test_stored_predictions_empty_store(api: TestClient) -> None:
    payload = api.get("/predictions").json()
    assert payload["status"] == "available"
    assert payload["items"] == []
    assert "No stored predictions" in payload["message"]


class _CountingStore(LocalPredictionStore):
    reads: list[str]

    def read(self, key: str) -> bytes:
        self.reads.append(key)
        return super().read(key)


def test_feed_refresh_reads_each_document_once(api: TestClient, tmp_path: Path) -> None:
    from api.routers.stored_predictions import refresh_documents

    lake = tmp_path / "lake"
    store = _CountingStore(lake)
    store.reads = []
    state = api.app.state.container
    state.prediction_store = store
    _processed_event(lake, "evt-1", SCORED_ID)
    score_new_events(LocalStatusReader(lake), store, _fake_score)
    store.reads.clear()

    assert len(refresh_documents(state)) == 1
    _processed_event(lake, "evt-2", SCORED_ID)
    score_new_events(LocalStatusReader(lake), store, _fake_score)
    store.reads.clear()
    assert len(refresh_documents(state)) == 2
    assert len(store.reads) == 1  # only the new document was read


def test_background_refresh_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from api.main import _background_refresh_enabled

    monkeypatch.delenv("CREDIT_RISK_BACKGROUND_REFRESH", raising=False)
    monkeypatch.delenv("CREDIT_RISK_BUCKET", raising=False)
    assert _background_refresh_enabled() is False
    monkeypatch.setenv("CREDIT_RISK_BUCKET", "bucket")
    assert _background_refresh_enabled() is True
    monkeypatch.setenv("CREDIT_RISK_BACKGROUND_REFRESH", "false")
    assert _background_refresh_enabled() is False


# --------------------------------------------------------------------------
# Local Lambda runner and producer replay options
# --------------------------------------------------------------------------


def test_local_runner_matches_lambda_rules(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    raw = lake / "raw/date=2026-11-11"
    raw.mkdir(parents=True)
    good = kp.build_event({"SK_ID_CURR": SCORED_ID, "AMT_CREDIT": 1.0}, 0)
    (raw / f"{good['event_id']}.json").write_text(json.dumps(good), encoding="utf-8")
    bad = dict(good, event_id="00000000-0000-0000-0000-000000000001", TARGET=1)
    (raw / f"{bad['event_id']}.json").write_text(json.dumps(bad), encoding="utf-8")

    counts = process_local_lake(lake)
    assert counts == {"processed": 1, "rejected_invalid": 1}
    assert (lake / f"processed/date=2026-11-11/{good['event_id']}.parquet").exists()
    assert list((lake / "rejected/date=2026-11-11").glob("lambda-*.json"))
    # re-running is idempotent
    assert process_local_lake(lake) == {"skipped_existing": 1, "rejected_invalid": 1}


def test_producer_replays_selected_ids_in_order_without_target(tmp_path: Path) -> None:
    csv_path = tmp_path / "application_train.csv"
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 1, 0, 1],
            "AMT_CREDIT": [10.0, 20.0, 30.0, 40.0],
        }
    ).to_csv(csv_path, index=False)
    ids_path = tmp_path / "ids.csv"
    pd.DataFrame({"SK_ID_CURR": [3, 1, 3]}).to_csv(ids_path, index=False)

    ids = kp.read_ids_file(ids_path)
    assert ids == [3, 1]
    rows = kp.read_applications(csv_path, limit=10, ids=ids)
    assert [row["SK_ID_CURR"] for row in rows] == [3, 1]
    assert all("TARGET" not in row for row in rows)


def test_invalid_demo_events_fail_validation() -> None:
    class Producer:
        def __init__(self) -> None:
            self.values: list[bytes] = []

        def produce(self, topic, key=None, value=None, on_delivery=None):
            self.values.append(value)

        def poll(self, timeout):
            return None

        def flush(self):
            return None

    producer = Producer()
    sent = kp.produce_invalid_events(
        [{"SK_ID_CURR": SCORED_ID}], producer, "topic", kp.DeliveryTracker()
    )
    assert sent == 1
    result = validate_event(producer.values[0])
    assert not result["valid"]
    assert any("event_timestamp" in error for error in result["errors"])
