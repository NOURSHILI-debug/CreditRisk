"""Dashboard views for the two-model API: comparison, feed, LSTM block."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from dashboard import data_access
from dashboard.components.prediction_view import SIMULATED_LABEL

COMPARISON = {
    "status": "available",
    "source": "comparison_results.json",
    "generated_at": "2026-11-30T06:11:01Z",
    "seed": 42,
    "primary_population": "history_only",
    "models": {"XGBoost": {"model_name": "XGBoost"}, "LSTM": {"model_name": "LSTM"}},
    "metrics": {
        "history_only": {
            "population": {"n_samples": 43697},
            "models": {
                "XGBoost": {
                    "threshold": 0.5,
                    "metrics": {"roc_auc": 0.7523, "pr_auc": 0.2363, "precision": 0.19, "recall": 0.58, "f1": 0.29},
                    "confusion_matrix": {"tn": 31345, "fp": 8761, "fn": 1501, "tp": 2090},
                },
                "LSTM": {
                    "threshold": 0.57,
                    "metrics": {"roc_auc": 0.6308, "pr_auc": 0.149, "precision": 0.155, "recall": 0.311, "f1": 0.207},
                    "confusion_matrix": {"tn": 34020, "fp": 6086, "fn": 2473, "tp": 1118},
                },
            },
        }
    },
    "bootstrap": {
        "population": "history_only",
        "n_samples": 43697,
        "n_resamples": 1000,
        "method": "paired percentile bootstrap",
        "metrics": [
            {
                "metric": "roc_auc",
                "xgboost": 0.7523,
                "lstm": 0.6308,
                "difference_xgboost_minus_lstm": 0.1215,
                "difference_ci": [0.1097, 0.1326],
                "significant": True,
                "better_model": "XGBoost",
            }
        ],
    },
    "bootstrap_wins": {"XGBoost": 1, "LSTM": 0, "total": 1, "all_significant": True},
    "limitations": ["XGBoost uses application-form features; LSTM uses installment payment sequences."],
    "lstm_serving": {"scored_applicants": 43697, "no_history_applicants": 2430},
}

FEED = {
    "status": "available",
    "source": "simulated_streaming",
    "label": SIMULATED_LABEL,
    "location": "local_lake",
    "event_count": 1,
    "total_records": 2,
    "message": "ok",
    "items": [
        {
            "event_id": "e1",
            "application_id": 120321,
            "model_name": "XGBoost",
            "status": "available",
            "default_risk_probability": 0.4915,
            "risk_level": "MEDIUM",
            "event_timestamp": "2026-11-11T10:15:30Z",
            "scored_at": "2026-12-02T10:01:34Z",
        },
        {
            "event_id": "e1",
            "application_id": 120321,
            "model_name": "LSTM",
            "status": "available",
            "default_risk_probability": 0.4434,
            "risk_level": "MEDIUM",
            "event_timestamp": "2026-11-11T10:15:30Z",
            "scored_at": "2026-12-02T10:01:34Z",
        },
    ],
}


def _pipeline() -> data_access.PipelineStatusSnapshot:
    return data_access.PipelineStatusSnapshot(
        status="available",
        raw_count=51,
        processed_count=49,
        rejected_count=6,
        error_count=6,
        predictions_count=49,
        source="simulated_streaming",
        generated_at="2026-12-02T10:00:00Z",
        last_event_timestamp="2026-11-11T10:15:45Z",
    )


def _unavailable(*_args, **_kwargs):
    raise data_access.DataSourceUnavailableError("Model comparison artifact is not available.")


def test_comparison_page_renders_artifact_values(monkeypatch) -> None:
    monkeypatch.setattr(data_access, "get_model_comparison", lambda: COMPARISON)
    app = AppTest.from_string(
        "from dashboard.pages.xgb_lstm_comparison import render_xgb_lstm_comparison\n"
        "render_xgb_lstm_comparison()\n"
    ).run(timeout=30)
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Test applicants compared"] == "43,697"
    assert metrics["ROC-AUC  XGBoost / LSTM"] == "0.752 / 0.631"
    assert any("Different input data" in item.value for item in app.warning)


def test_comparison_page_missing_artifact_shows_not_available(monkeypatch) -> None:
    monkeypatch.setattr(data_access, "get_model_comparison", _unavailable)
    app = AppTest.from_string(
        "from dashboard.pages.xgb_lstm_comparison import render_xgb_lstm_comparison\n"
        "render_xgb_lstm_comparison()\n"
    ).run(timeout=30)
    assert not app.exception
    assert any("not available" in item.value for item in app.warning)
    assert not app.metric


def test_live_predictions_page_shows_label_feed_and_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(data_access, "get_pipeline_status", _pipeline)
    monkeypatch.setattr(data_access, "get_stored_predictions", lambda *a, **k: FEED)
    app = AppTest.from_string(
        "from dashboard.pages.live_predictions import render_live_predictions\n"
        "render_live_predictions()\n"
    ).run(timeout=30)
    assert not app.exception
    assert any(SIMULATED_LABEL in item.value for item in app.info)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Stored predictions"] == "49"
    assert metrics["Rejected (DLQ)"] == "6"
    assert metrics["LSTM scored"] == "1"
    assert len(app.dataframe) == 1


def test_live_predictions_empty_feed_has_no_placeholder_rows(monkeypatch) -> None:
    monkeypatch.setattr(data_access, "get_pipeline_status", _pipeline)
    monkeypatch.setattr(
        data_access,
        "get_stored_predictions",
        lambda *a, **k: {**FEED, "items": [], "event_count": 0, "total_records": 0},
    )
    app = AppTest.from_string(
        "from dashboard.pages.live_predictions import render_live_predictions\n"
        "render_live_predictions()\n"
    ).run(timeout=30)
    assert not app.exception
    assert any("No stored predictions yet" in item.value for item in app.info)
    assert len(app.dataframe) == 0


def test_lstm_block_explains_no_prediction() -> None:
    app = AppTest.from_string(
        "from dashboard.components.prediction_view import render_lstm_result\n"
        "render_lstm_result({'status': 'no_prediction', 'reason': 'no_installment_history',"
        " 'fallback': {'probability': 0.65, 'risk_level': 'HIGH'}})\n"
    ).run(timeout=30)
    assert not app.exception
    assert any("no_prediction (LSTM)" in item.value for item in app.warning)
    assert any("no installment payment history" in item.value for item in app.warning)
    assert any("XGBoost fallback: 65.0%" in item.value for item in app.caption)


def test_feed_reasons_are_blank_or_short_never_nan() -> None:
    import math

    from dashboard.components.prediction_view import _short_reason, reason_text

    assert reason_text(None) == ""
    assert reason_text(math.nan) == ""
    assert _short_reason(math.nan) == ""
    assert _short_reason("no_installment_history") == "no installment history"
    assert _short_reason("not_in_batch_scored_split") == "not in scored test split"


def test_pipeline_snapshot_reads_predictions_count() -> None:
    snapshot = data_access.normalize_pipeline_status_response(
        {
            "status": "available",
            "counts": {"raw": 1, "processed": 1, "rejected": 0, "predictions": 1},
            "error_count": 0,
            "source": "simulated_streaming",
            "generated_at": "2026-12-02T10:00:00Z",
            "message": "ok",
        }
    )
    assert snapshot.predictions_count == 1


def test_mock_mode_requires_explicit_flag(monkeypatch) -> None:
    from dashboard.app import mock_mode_enabled

    monkeypatch.delenv("CREDIT_RISK_ENABLE_MOCK", raising=False)
    assert mock_mode_enabled() is False
    monkeypatch.setenv("CREDIT_RISK_ENABLE_MOCK", "1")
    assert mock_mode_enabled() is True


def test_feed_shows_a_dash_not_none_for_no_prediction_rows() -> None:
    from dashboard.components.prediction_view import feed_display, feed_frame

    display = feed_display(
        feed_frame(
            [
                {"application_id": 188319, "model_name": "XGBoost", "status": "available",
                 "default_risk_probability": 0.59109, "risk_level": "MEDIUM", "reason": None},
                {"application_id": 188319, "model_name": "LSTM", "status": "no_prediction",
                 "default_risk_probability": None, "risk_level": None,
                 "reason": "no_installment_history"},
            ]
        )
    )

    assert list(display["P(repayment difficulty)"]) == ["0.591", "—"]
    assert list(display["Risk band"]) == ["MEDIUM", "—"]
    assert list(display["Reason"]) == ["", "no installment history"]
    shown = display[["P(repayment difficulty)", "Risk band", "Reason"]].to_string()
    assert "None" not in shown and "nan" not in shown

def test_explanation_table_says_missing_not_none() -> None:
    import math

    from dashboard.pages.application_explorer import observed_value_text

    assert observed_value_text(None) == "missing"
    assert observed_value_text(math.nan) == "missing"
    assert observed_value_text(0.1331) == "0.1331"
    assert observed_value_text(373500.0) == "373500"
    assert observed_value_text(-735) == "-735"
    assert observed_value_text("Higher education") == "Higher education"


def test_feed_timestamps_are_shortened_to_the_second() -> None:
    from dashboard.components.prediction_view import feed_display, feed_frame

    display = feed_display(
        feed_frame(
            [
                {"application_id": 214962, "model_name": "XGBoost", "status": "available",
                 "default_risk_probability": 0.6558, "risk_level": "HIGH",
                 "event_timestamp": "2026-11-11T10:15:30Z",
                 "scored_at": "2026-12-02T15:45:06.774300+00:00"},
            ]
        )
    )

    assert display["Replayed event time"].iloc[0] == "2026-11-11 10:15:30"
    assert display["Scored at (UTC)"].iloc[0] == "2026-12-02 15:45:06"