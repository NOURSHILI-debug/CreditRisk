"""Deterministic, source-grounded aggregate credit-risk reports."""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from dashboard import data_access

SUPPORTED_PERIODS = ("7d", "30d", "90d", "all")
_EVALUATION_METRICS = ("ROC-AUC", "PR-AUC", "Precision", "Recall", "F1-score")


def _unavailable_evaluation() -> dict[str, Any]:
    return {
        "status": "unavailable",
        "models": {
            model: {metric: None for metric in _EVALUATION_METRICS}
            for model in ("XGBoost", "LSTM")
        },
        "statuses": {"XGBoost": "Not available", "LSTM": "Not available"},
        "evaluations": [],
        "evaluation_metadata": None,
        "comparison_available": False,
        "comparison_note": "Evaluation results are unavailable.",
    }


def _retrieve(call: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = call()
    except Exception as error:
        return None, f"{type(error).__name__}: data source retrieval failed."
    if not isinstance(value, dict):
        return None, "Malformed source response: expected an object."
    return value, None


def _application_section(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    if metrics is None:
        return {"status": "unavailable", "total_applications": None}
    raw = metrics.get("total_applications")
    count = raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else None
    return {
        "status": "available" if count is not None else "unavailable",
        "total_applications": count,
        "target_counts": None,
        "target_proportions": None,
        "risk_related_distributions": None,
        "note": "Application API exposes an allowlisted record count; TARGET is not exposed by applicant browsing.",
    }


def _prediction_section(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    if metrics is None:
        return {"status": "unavailable", "prediction_count": None, "average_probability": None}
    count = metrics.get("prediction_count")
    count = count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None
    summary = {
        "status": "available" if count is not None else "unavailable",
        "prediction_count": count,
        "risk_distribution": metrics.get("risk_distribution") if isinstance(metrics.get("risk_distribution"), Mapping) else None,
        "predicted_outcomes": metrics.get("predicted_outcomes") if isinstance(metrics.get("predicted_outcomes"), Mapping) else None,
        "average_probability": None,
        "source": metrics.get("source") if isinstance(metrics.get("source"), str) else None,
        "dataset_split": metrics.get("prediction_split") if isinstance(metrics.get("prediction_split"), str) else None,
        "provenance": "saved_historical_split_predictions",
        "note": "The API provides aggregate saved split predictions, not persistent per-application prediction history or mean probability.",
    }
    return summary


def _evaluation_section(result: Mapping[str, Any] | None) -> dict[str, Any]:
    if result is None:
        return _unavailable_evaluation()
    evaluations = result.get("evaluations")
    metadata = result.get("evaluation_metadata")
    return {
        "status": result.get("status", "unavailable"),
        "models": result.get("models") if isinstance(result.get("models"), Mapping) else _unavailable_evaluation()["models"],
        "statuses": result.get("statuses") if isinstance(result.get("statuses"), Mapping) else _unavailable_evaluation()["statuses"],
        "evaluations": evaluations if isinstance(evaluations, list) else [],
        "evaluation_metadata": metadata if isinstance(metadata, Mapping) else None,
        "comparison_available": result.get("comparison_available") is True,
        "comparison_note": result.get("comparison_note") if isinstance(result.get("comparison_note"), str) else "Comparable evaluation results are unavailable.",
    }


SIMULATED_LABEL = "Simulated streaming (historical replay)"


def _pipeline_snapshot() -> dict[str, Any]:
    snapshot = data_access.get_pipeline_status()
    return dataclasses.asdict(snapshot) if dataclasses.is_dataclass(snapshot) else snapshot


def _stored_feed() -> dict[str, Any]:
    return data_access.get_stored_predictions(limit=500)


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _streaming_section(
    pipeline: Mapping[str, Any] | None,
    feed: Mapping[str, Any] | None,
    window_start: datetime | None,
    window_end: datetime | None,
) -> dict[str, Any]:
    """Replayed events and the predictions stored for them, filtered by scoring time."""
    section: dict[str, Any] = {
        "status": "unavailable",
        "label": SIMULATED_LABEL,
        "pipeline_counts": None,
        "last_event_timestamp": None,
        "stored_predictions": None,
        "timestamp_field": "prediction_timestamp",
    }
    if isinstance(pipeline, Mapping) and pipeline.get("status") == "available":
        section["pipeline_counts"] = {
            "raw": pipeline.get("raw_count"),
            "processed": pipeline.get("processed_count"),
            "rejected": pipeline.get("rejected_count"),
            "stored_predictions": pipeline.get("predictions_count"),
        }
        section["last_event_timestamp"] = pipeline.get("last_event_timestamp")
        section["status"] = "available"
    items = feed.get("items") if isinstance(feed, Mapping) else None
    if isinstance(items, list):
        in_window = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            moment = _parse_time(item.get("prediction_timestamp"))
            if window_start is not None and (
                moment is None or not window_start <= moment <= window_end
            ):
                continue
            in_window.append(item)
        xgboost = [
            item for item in in_window
            if item.get("model_name") == "XGBoost" and item.get("status") == "available"
        ]
        probabilities = [
            float(item["default_risk_probability"])
            for item in xgboost
            if isinstance(item.get("default_risk_probability"), (int, float))
        ]
        risk_levels: dict[str, int] = {}
        for item in xgboost:
            level = item.get("risk_level")
            if isinstance(level, str):
                risk_levels[level] = risk_levels.get(level, 0) + 1
        lstm = [item for item in in_window if item.get("model_name") == "LSTM"]
        section["stored_predictions"] = {
            "records_in_period": len(in_window),
            "events_in_period": len({item.get("event_id") for item in in_window}),
            "xgboost_scored": len(xgboost),
            "xgboost_mean_probability": round(sum(probabilities) / len(probabilities), 4)
            if probabilities
            else None,
            "xgboost_risk_levels": risk_levels,
            "lstm_scored": sum(item.get("status") == "available" for item in lstm),
            "lstm_no_prediction": sum(item.get("status") == "no_prediction" for item in lstm),
            "records_examined": len(items),
            "note": "Newest stored records returned by GET /predictions (at most 500).",
        }
        section["status"] = "available"
    return section


def _metric_text(values: Any) -> str:
    if not isinstance(values, Mapping):
        return "unavailable"
    parts = []
    for name in _EVALUATION_METRICS:
        value = values.get(name)
        parts.append(
            f"{name} {value:.4f}"
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else f"{name} unavailable"
        )
    return ", ".join(parts)


def _get_model_comparison() -> dict[str, Any]:
    # Reuse the existing wrapper's strict metric and protocol comparability
    # checks while avoiding an import cycle during module initialization.
    from agent.tools import get_model_comparison

    return get_model_comparison()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _period_window(period: str, reference_time: datetime) -> tuple[datetime | None, datetime | None]:
    """Return an inclusive UTC window; None bounds represent the all-data scope."""
    end = (
        reference_time.replace(tzinfo=timezone.utc)
        if reference_time.tzinfo is None
        else reference_time.astimezone(timezone.utc)
    )
    if period == "all":
        return None, None
    return end - timedelta(days=int(period[:-1])), end


def _coverage_section(
    *,
    timestamp_field: str | None,
    recorded_at: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "unsupported",
        "records_included": None,
        "timestamp_field": timestamp_field,
        "recorded_at": recorded_at,
        "reason": (
            "The source provides an aggregate or snapshot without timestamped records "
            "and a period filter; the requested period was not applied."
        ),
    }


def _number(value: Any) -> str:
    """A count for the report: 307511 -> "307,511"; None -> "Unavailable"."""
    if value is None:
        return "Unavailable"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _counts_text(counts: Any) -> str:
    """{"LOW": 23272, "HIGH": 7031} -> "LOW 23,272, HIGH 7,031" (no raw dict)."""
    if not isinstance(counts, Mapping) or not counts:
        return "Unavailable"
    order = ["LOW", "MEDIUM", "HIGH"]
    keys = [key for key in order if key in counts] + [key for key in counts if key not in order]
    return ", ".join(f"{key} {_number(counts[key])}" for key in keys)


def _markdown(report: Mapping[str, Any]) -> str:
    metadata = report["metadata"]
    apps = report["application_statistics"]
    predictions = report["prediction_statistics"]
    evaluation = report["model_evaluation"]
    source = " / ".join(
        str(item) for item in (predictions.get("dataset_split"), predictions.get("source")) if item
    )
    lines = [
        f"# {metadata['title']}",
        f"Requested period: **{metadata['requested_period']}**. "
        f"Actual coverage: {str(metadata['actual_coverage']).rstrip('.')}.",
        f"Status: **{report['status']}**.",
        "",
        "## Executive summary",
        f"- Applications: {_number(apps.get('total_applications'))}",
        f"- Saved predictions: {_number(predictions.get('prediction_count'))}",
        f"- Model evaluation: {evaluation.get('status')}",
        "",
        "## Application statistics",
        f"- Total applications: {_number(apps.get('total_applications'))}",
        "- TARGET class counts and proportions: unavailable through the current applicant API.",
        "",
        "## Prediction statistics",
        f"- Saved prediction count: {_number(predictions.get('prediction_count'))}",
        f"- Source: {source or 'Unavailable'}",
        f"- Risk distribution: {_counts_text(predictions.get('risk_distribution'))}",
        "- Average predicted probability: unavailable from aggregate source.",
        "",
        "## Model evaluation",
    ]
    if metadata.get("source_mode") == "mock":
        lines.insert(
            3,
            "**Synthetic mock report:** application records and predictions are generated examples. No trained-model evaluation results are available.",
        )
    for model in ("XGBoost", "LSTM"):
        status = evaluation.get("statuses", {}).get(model, "Not available")
        lines.append(
            f"- {model} ({status}): {_metric_text(evaluation.get('models', {}).get(model))}"
        )
    lines.extend([
        f"- Direct comparison available: {'yes' if evaluation.get('comparison_available') else 'no'}",
        f"- {evaluation.get('comparison_note')}",
        "",
    ])
    streaming = report.get("simulated_streaming")
    if isinstance(streaming, Mapping):
        lines.append(f"## {SIMULATED_LABEL}")
        counts = streaming.get("pipeline_counts")
        if isinstance(counts, Mapping):
            lines.append(
                "- Pipeline objects: raw {raw}, processed {processed}, rejected (DLQ) "
                "{rejected}, stored prediction documents {stored_predictions}".format(
                    **{key: counts.get(key, "unavailable") for key in (
                        "raw", "processed", "rejected", "stored_predictions"
                    )}
                )
            )
            lines.append(
                f"- Latest replayed event timestamp: {streaming.get('last_event_timestamp') or 'unavailable'}"
            )
        else:
            lines.append("- Pipeline status: unavailable")
        stored = streaming.get("stored_predictions")
        if isinstance(stored, Mapping):
            mean = stored.get("xgboost_mean_probability")
            lines.extend(
                [
                    f"- Stored predictions in the requested period (by prediction_timestamp): "
                    f"{stored.get('records_in_period')} records for {stored.get('events_in_period')} replayed events",
                    f"- XGBoost: {stored.get('xgboost_scored')} scored, mean probability "
                    f"{mean if mean is not None else 'unavailable'}, risk levels {_counts_text(stored.get('xgboost_risk_levels'))}",
                    f"- LSTM: {stored.get('lstm_scored')} batch scores, {stored.get('lstm_no_prediction')} no_prediction (XGBoost fallback)",
                ]
            )
        else:
            lines.append("- Stored predictions: unavailable")
        lines.append("")
    lines.append("## Data quality and limitations")
    coverage = metadata.get("period_coverage", {})
    lines.extend(
        [
            "",
            "## Period coverage",
            f"- Coverage status: {coverage.get('status', 'unavailable')}",
            f"- UTC window: {coverage.get('window_start') or 'not bounded'} to {coverage.get('window_end') or 'not bounded'}",
        ]
    )
    for section, details in coverage.get("sections", {}).items():
        if isinstance(details, Mapping):
            lines.append(
                f"- {str(section).replace('_', ' ').capitalize()}: {details.get('status')}; records included: "
                f"{details.get('records_included') if details.get('records_included') is not None else 'unknown'}; "
                f"{details.get('reason', 'No coverage detail available.')}"
            )
    quality = report["data_quality"]
    lines.extend(f"- {item}" for item in quality["limitations"])
    lines.extend(f"- Missing source: {item}" for item in quality["missing_data"])
    return "\n".join(lines)


def generate_report(period: str) -> dict[str, Any]:
    """Generate a report for an accepted scope, explicitly recording actual coverage."""
    if not isinstance(period, str) or period not in SUPPORTED_PERIODS:
        raise ValueError(f"period must be one of: {', '.join(SUPPORTED_PERIODS)}.")

    generated_at = _utc_now()
    window_start, window_end = _period_window(period, generated_at)
    application_result, application_error = _retrieve(_application_count_only)
    prediction_result, prediction_error = _retrieve(data_access.get_prediction_summary)
    comparison_result, evaluation_error = _retrieve(_get_model_comparison)
    pipeline_result, _pipeline_error = _retrieve(_pipeline_snapshot)
    feed_result, _feed_error = _retrieve(_stored_feed)

    application_payload = application_result
    prediction_payload = prediction_result
    evaluation_payload = _evaluation_section(comparison_result)
    application_section = _application_section(application_payload)
    prediction_section = _prediction_section(prediction_payload)
    streaming_section = _streaming_section(
        pipeline_result, feed_result, window_start, window_end
    )
    stored = streaming_section["stored_predictions"]
    streaming_coverage = {
        "status": "applied" if stored is not None else "unavailable",
        "records_included": stored["records_in_period"] if stored is not None else None,
        "timestamp_field": "prediction_timestamp",
        "recorded_at": None,
        "reason": (
            "Stored predictions are timestamped, so the requested period was applied "
            "to them (scoring time, not the historical application date)."
            if stored is not None
            else "Stored predictions are unavailable."
        ),
    }
    missing = []
    if application_payload is None:
        missing.append("application statistics")
    if prediction_payload is None:
        missing.append("saved prediction summary")
    if comparison_result is None or evaluation_payload["status"] in {"unavailable", "error", "invalid"}:
        missing.append("model evaluation")
    evaluation_metadata = evaluation_payload.get("evaluation_metadata")
    evaluation_recorded_at = (
        evaluation_metadata.get("generated_at")
        if isinstance(evaluation_metadata, Mapping)
        else None
    )
    if isinstance(evaluation_recorded_at, str):
        try:
            parsed_timestamp = datetime.fromisoformat(
                evaluation_recorded_at.replace("Z", "+00:00")
            )
            if parsed_timestamp.tzinfo is None:
                parsed_timestamp = parsed_timestamp.replace(tzinfo=timezone.utc)
            evaluation_recorded_at = parsed_timestamp.astimezone(timezone.utc).isoformat()
        except ValueError:
            evaluation_recorded_at = None
    else:
        evaluation_recorded_at = None
    period_coverage = {
        "status": "partial",
        "timezone": "UTC",
        "window_start": window_start.isoformat() if window_start else None,
        "window_end": window_end.isoformat() if window_end else None,
        "sections": {
            "application_statistics": _coverage_section(timestamp_field=None),
            "prediction_statistics": _coverage_section(timestamp_field=None),
            "model_evaluation": _coverage_section(
                timestamp_field="generated_at",
                recorded_at=evaluation_recorded_at,
            ),
            "simulated_streaming": streaming_coverage,
        },
    }
    limitations = [
        "The requested period was not applied: the application snapshot and saved prediction summary contain no timestamped records or period filters.",
        "An evaluation generated_at timestamp describes artifact time only; it does not date-filter aggregate metrics by prediction or application date.",
        "Actual coverage is limited to the available application snapshot and named historical split; complete lifetime coverage is not established.",
        "TARGET counts and proportions are unavailable because the application API field allowlist excludes TARGET.",
        "Average predicted probability is unavailable because the aggregate prediction API does not return probabilities.",
        "Fresh per-application inference is not a saved historical prediction and is not included in these statistics.",
    ]
    if application_error:
        limitations.append(f"Application source issue: {application_error}")
    if prediction_error:
        limitations.append(f"Prediction source issue: {prediction_error}")
    if evaluation_error:
        limitations.append(f"Evaluation source issue: {evaluation_error}")
    evaluation_available = (
        comparison_result is not None
        and evaluation_payload["status"] not in {"unavailable", "error", "invalid"}
    )
    sources = [
        name
        for name, available in (
            ("application API", application_payload is not None),
            ("saved prediction summary", prediction_payload is not None),
            ("model evaluation API", evaluation_available),
        )
        if available
    ]
    available_count = sum(
        (application_payload is not None, prediction_payload is not None, evaluation_available)
    )
    # Source retrieval can be successful while temporal coverage is unsupported.
    status = "partial" if available_count else "unavailable"
    report: dict[str, Any] = {
        "status": status,
        "source_mode": data_access.get_provider_name(),
        "metadata": {
            "report_type": "credit_risk",
            "title": "Credit Risk Intelligence Report",
            "requested_period": period,
            "generated_at": generated_at.isoformat(),
            "actual_coverage": (
                "Deterministic synthetic applicant sample and illustrative predictions; no trained evaluation results or real historical coverage are available."
                if data_access.is_mock_mode()
                else "Current API application snapshot plus named historical prediction/evaluation split(s); no date filtering was applied because record timestamps and period filters are unavailable."
            ),
            "period_filtering_supported": False,
            "period_coverage": period_coverage,
            "sources": sources,
            "source_mode": data_access.get_provider_name(),
        },
        "executive_summary": {
            "application_count": application_section["total_applications"],
            "saved_prediction_count": prediction_section["prediction_count"],
            "evaluation_status": evaluation_payload["status"],
            "limitations": limitations,
        },
        "application_statistics": application_section,
        "prediction_statistics": prediction_section,
        "model_evaluation": evaluation_payload,
        "model_comparison": {
            "available": evaluation_payload["comparison_available"],
            "note": evaluation_payload["comparison_note"],
        },
        "simulated_streaming": streaming_section,
        "data_quality": {"missing_data": missing, "limitations": limitations, "warnings": []},
    }
    report["markdown"] = _markdown(report)
    return report


def _application_count_only() -> dict[str, Any]:
    _, total = data_access.get_applications_page(
        limit=1, offset=0, fields=[data_access.APPLICATION_ID_COLUMN]
    )
    return {"total_applications": total}
