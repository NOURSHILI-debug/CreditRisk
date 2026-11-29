from __future__ import annotations

import httpx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data_access
from dashboard.api_client import APIClient


@pytest.fixture(autouse=True)
def _restore_data_mode():
    previous_mode = data_access._DATA_MODE_OVERRIDE.get()
    yield
    data_access._DATA_MODE_OVERRIDE.set(previous_mode)


def _client(handler) -> tuple[APIClient, httpx.Client]:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return APIClient("http://api.test", client=http_client), http_client


def _available_payload() -> dict[str, object]:
    return {
        "status": "available",
        "counts": {"raw": 3, "processed": 2, "rejected": 1},
        "last_event_timestamp": "2026-11-29T09:00:00Z",
        "error_count": 1,
        "source": "simulated_streaming",
        "generated_at": "2026-11-29T09:05:00+00:00",
        "message": "Pipeline counts come from the simulated streaming lake.",
    }


def test_api_client_requests_pipeline_status_path() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline/status"
        assert request.method == "GET"
        return httpx.Response(200, json=_available_payload())

    client, http_client = _client(handler)
    try:
        payload = client.pipeline_status()
    finally:
        http_client.close()
    assert payload["counts"]["processed"] == 2


def test_data_access_normalizes_pipeline_status(monkeypatch: pytest.MonkeyPatch) -> None:
    data_access.set_data_mode("api")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline/status"
        return httpx.Response(200, json=_available_payload())

    client, http_client = _client(handler)
    monkeypatch.setattr(data_access, "_client", lambda: client)
    try:
        status = data_access.get_pipeline_status()
    finally:
        http_client.close()

    assert status.status == "available"
    assert status.raw_count == 3
    assert status.processed_count == 2
    assert status.rejected_count == 1
    assert status.error_count == 1
    assert status.last_event_timestamp == "2026-11-29T09:00:00Z"
    assert status.source == "simulated_streaming"


def test_data_access_keeps_503_unavailable_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_access.set_data_mode("api")
    payload = {
        "status": "unavailable",
        "counts": {"raw": None, "processed": None, "rejected": None},
        "last_event_timestamp": None,
        "error_count": None,
        "source": "simulated_streaming",
        "generated_at": "2026-11-29T09:05:00+00:00",
        "message": "No pipeline data is available.",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline/status"
        return httpx.Response(503, json=payload)

    client, http_client = _client(handler)
    monkeypatch.setattr(data_access, "_client", lambda: client)
    try:
        status = data_access.get_pipeline_status()
    finally:
        http_client.close()

    assert status.status == "unavailable"
    assert status.raw_count is None
    assert status.error_count is None
    assert status.message == payload["message"]


def test_data_access_rejects_malformed_pipeline_status() -> None:
    with pytest.raises(data_access.MalformedProviderResponseError):
        data_access.normalize_pipeline_status_response(
            {"status": "available", "counts": {"raw": "3"}, "source": "simulated_streaming"}
        )


def test_data_access_unreachable_pipeline_api_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_access.set_data_mode("api")

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.ConnectError("connection refused")

    client, http_client = _client(handler)
    monkeypatch.setattr(data_access, "_client", lambda: client)
    try:
        with pytest.raises(data_access.DataSourceUnavailableError):
            data_access.get_pipeline_status()
    finally:
        http_client.close()


def test_mock_mode_never_supplies_pipeline_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_access.set_data_mode("mock")

    def unexpected_client() -> APIClient:
        raise AssertionError("mock mode must not call the API")

    monkeypatch.setattr(data_access, "_client", unexpected_client)
    status = data_access.get_pipeline_status()
    assert status.status == "unavailable"
    assert status.raw_count is None
    assert "mock mode" in status.message.lower()


def _patch_overview(monkeypatch: pytest.MonkeyPatch, pipeline: object) -> None:
    monkeypatch.setattr(
        data_access,
        "get_api_health",
        lambda: {"status": "ok", "data_available": True, "model_loaded": True},
    )
    monkeypatch.setattr(
        data_access,
        "get_overview_metrics",
        lambda: {
            "total_applications": 10,
            "prediction_count": 5,
            "prediction_split": "test",
            "predicted_outcomes": {
                "no_defined_repayment_difficulty": 3,
                "repayment_difficulty": 2,
            },
            "risk_distribution": {"LOW": 2, "MEDIUM": 2, "HIGH": 1},
            "risk_bands": {"low_upper": 0.3, "medium_upper": 0.6},
            "decision_threshold": 0.5,
            "source": "test_predictions.csv",
        },
    )
    monkeypatch.setattr(
        data_access,
        "get_model_evaluation_results",
        lambda _split: pd.DataFrame(columns=["model", "metric", "value"]),
    )
    monkeypatch.setattr(
        data_access,
        "get_model_info",
        lambda: {"model_name": "XGBoost", "thresholds": {}},
    )
    monkeypatch.setattr(data_access, "get_pipeline_status", lambda: pipeline)


def _run_overview() -> AppTest:
    return AppTest.from_string(
        "from dashboard.pages.overview import render_overview\nrender_overview()\n"
    ).run(timeout=30)


def test_overview_shows_real_pipeline_counts_and_streaming_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_overview(monkeypatch, data_access.normalize_pipeline_status_response(_available_payload()))

    app = _run_overview()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Raw events"] == "3"
    assert metrics["Processed parquet"] == "2"
    assert metrics["Rejected events"] == "1"
    assert metrics["Errors"] == "1"
    assert any("simulated streaming" in caption.value for caption in app.caption)
    assert any("2026-11-29T09:00:00Z" in caption.value for caption in app.caption)


def test_overview_pipeline_unavailable_has_no_substitute_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_overview(
        monkeypatch,
        data_access.PipelineStatusSnapshot(
            status="unavailable", message="No pipeline data is available."
        ),
    )

    app = _run_overview()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert "Raw events" not in metrics
    assert "Processed parquet" not in metrics
    assert any("Pipeline status is unavailable" in warning.value for warning in app.warning)
