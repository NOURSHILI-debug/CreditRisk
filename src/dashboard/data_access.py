from __future__ import annotations

import math
import os
import re
from contextvars import ContextVar
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any, Literal

import pandas as pd

from dashboard.api_client import (
    APIClient,
    APIClientError,
    APIResponseError,
    APIUnavailableError,
)
from dashboard.providers import mock_provider

APPLICATION_ID_COLUMN = "SK_ID_CURR"
MODEL_METRICS = ("ROC-AUC", "PR-AUC", "Precision", "Recall", "F1-score")
_MODEL_IDS = {"xgboost": "XGBoost", "lstm": "LSTM"}
_METRIC_IDS = {
    "rocauc": "ROC-AUC",
    "prauc": "PR-AUC",
    "precision": "Precision",
    "recall": "Recall",
    "f1score": "F1-score",
}


def _identifier(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


class DataAccessError(RuntimeError):
    """Base error for dashboard data-provider failures."""


class DataSourceUnavailableError(DataAccessError):
    """The FastAPI source cannot supply dashboard data."""


class MalformedProviderResponseError(DataAccessError):
    """The API returned data outside its documented response contract."""


def _client() -> APIClient:
    return APIClient()


def _mock_call(function: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except mock_provider.MockConfigurationError as error:
        raise DataModeConfigurationError(str(error)) from error
    except mock_provider.MockProviderError as error:
        raise MalformedProviderResponseError(str(error)) from error


class DataModeConfigurationError(DataAccessError, ValueError):
    """The configured dashboard data mode is unsupported."""


_DATA_MODE_OVERRIDE: ContextVar[str | None] = ContextVar(
    "credit_risk_data_mode_override", default=None
)
_DATA_MODES = {"api", "mock"}


def configured_data_mode() -> str:
    """Read the initial mode from the environment without a silent fallback."""
    mode = os.environ.get("CREDIT_RISK_DATA_MODE", "api").strip().lower()
    if mode not in _DATA_MODES:
        raise DataModeConfigurationError(
            "CREDIT_RISK_DATA_MODE must be either 'api' or 'mock'."
        )
    return mode


def set_data_mode(mode: str) -> None:
    """Set the active mode for the current Streamlit run/request context."""
    normalized = mode.strip().lower() if isinstance(mode, str) else ""
    if normalized not in _DATA_MODES:
        raise DataModeConfigurationError(
            "Data mode must be either 'api' or 'mock'."
        )
    _DATA_MODE_OVERRIDE.set(normalized)


def get_data_mode() -> str:
    mode = _DATA_MODE_OVERRIDE.get()
    return mode if mode is not None else configured_data_mode()


def get_provider_name() -> str:
    return "mock" if is_mock_mode() else "fastapi"


def is_mock_mode() -> bool:
    return get_data_mode() == "mock"


ApplicationLookupStatus = Literal[
    "found",
    "invalid_id",
    "not_found",
    "unavailable",
    "duplicate",
]


@dataclass(frozen=True)
class ApplicationLookupResult:
    status: ApplicationLookupStatus
    application: pd.Series | None = None


PredictionStatus = Literal[
    "available",
    "no_prediction",
    "not_found",
    "unavailable",
    "model_unavailable",
    "invalid",
    "error",
]


@dataclass(frozen=True)
class CreditRiskPrediction:
    status: PredictionStatus
    probability: float | None = None
    risk_level: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    prediction_timestamp: str | None = None
    explanation: Any = None
    message: str | None = None


def _prediction_metadata(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, (str, Real, datetime, date)):
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        return None
    return value.isoformat() if isinstance(value, (datetime, date)) else str(value)


def normalize_prediction_response(response: Any) -> CreditRiskPrediction:
    if response is None:
        return CreditRiskPrediction(
            status="no_prediction",
            message="No prediction was returned for this application.",
        )
    if not isinstance(response, Mapping):
        return CreditRiskPrediction(
            status="invalid",
            message="The prediction API returned a malformed response.",
        )

    status = response.get("status")
    if status in (
        "unavailable",
        "model_unavailable",
        "no_prediction",
        "not_found",
        "error",
    ):
        return CreditRiskPrediction(
            status=status,
            model_name=_prediction_metadata(response.get("model_name")),
            model_version=_prediction_metadata(response.get("model_version")),
            prediction_timestamp=_prediction_metadata(
                response.get("prediction_timestamp")
            ),
            message=_prediction_metadata(response.get("message")),
        )
    if status != "available":
        return CreditRiskPrediction(
            status="invalid",
            message="The prediction API returned an unsupported status.",
        )

    raw_probability = response.get("probability")
    if isinstance(raw_probability, bool) or not isinstance(raw_probability, Real):
        return CreditRiskPrediction(
            status="invalid",
            message="The prediction response does not contain a valid probability.",
        )
    probability = float(raw_probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        return CreditRiskPrediction(
            status="invalid",
            message="The prediction probability must be between 0 and 1.",
        )

    risk_level = response.get("risk_level")
    if risk_level not in (None, "LOW", "MEDIUM", "HIGH"):
        return CreditRiskPrediction(
            status="invalid",
            message="The prediction response contains an invalid risk category.",
        )
    return CreditRiskPrediction(
        status="available",
        probability=probability,
        risk_level=risk_level,
        model_name=_prediction_metadata(response.get("model_name")),
        model_version=_prediction_metadata(response.get("model_version")),
        prediction_timestamp=_prediction_metadata(
            response.get("prediction_timestamp")
        ),
        explanation=response.get("explanation"),
        message=_prediction_metadata(response.get("message")),
    )


PipelineStatusState = Literal["available", "unavailable"]
PIPELINE_STATUS_SOURCE = "simulated_streaming"


@dataclass(frozen=True)
class PipelineStatusSnapshot:
    status: PipelineStatusState
    raw_count: int | None = None
    processed_count: int | None = None
    rejected_count: int | None = None
    last_event_timestamp: str | None = None
    error_count: int | None = None
    source: str | None = None
    generated_at: str | None = None
    message: str | None = None
    predictions_count: int | None = None


def _pipeline_count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MalformedProviderResponseError(
            f"The pipeline status {field} count is invalid."
        )
    return value


def normalize_pipeline_status_response(response: Any) -> PipelineStatusSnapshot:
    if not isinstance(response, Mapping):
        raise MalformedProviderResponseError(
            "The pipeline status API returned a malformed response."
        )
    status = response.get("status")
    if status not in ("available", "unavailable"):
        raise MalformedProviderResponseError(
            "The pipeline status API returned an unsupported status."
        )
    message = _prediction_metadata(response.get("message"))
    source = _prediction_metadata(response.get("source"))
    generated_at = _prediction_metadata(response.get("generated_at"))
    last_event_timestamp = _prediction_metadata(
        response.get("last_event_timestamp")
    )
    if status == "unavailable":
        return PipelineStatusSnapshot(
            status="unavailable",
            source=source,
            generated_at=generated_at,
            message=message,
        )
    if source != PIPELINE_STATUS_SOURCE:
        raise MalformedProviderResponseError(
            "The pipeline status source is not the simulated streaming source."
        )
    if not generated_at:
        raise MalformedProviderResponseError(
            "The pipeline status response has no generated timestamp."
        )
    counts = response.get("counts")
    if not isinstance(counts, Mapping):
        raise MalformedProviderResponseError(
            "The pipeline status API returned malformed counts."
        )
    error_count = _pipeline_count(response.get("error_count"), "error")
    predictions = counts.get("predictions")
    return PipelineStatusSnapshot(
        status="available",
        raw_count=_pipeline_count(counts.get("raw"), "raw"),
        processed_count=_pipeline_count(counts.get("processed"), "processed"),
        rejected_count=_pipeline_count(counts.get("rejected"), "rejected"),
        last_event_timestamp=last_event_timestamp,
        error_count=error_count,
        source=source,
        generated_at=generated_at,
        message=message,
        predictions_count=(
            None if predictions is None else _pipeline_count(predictions, "predictions")
        ),
    )


def get_pipeline_status() -> PipelineStatusSnapshot:
    if is_mock_mode():
        return PipelineStatusSnapshot(
            status="unavailable",
            source=PIPELINE_STATUS_SOURCE,
            message=(
                "Pipeline status requires the real API; mock mode does not "
                "supply pipeline data."
            ),
        )
    try:
        response = _client().pipeline_status()
    except APIResponseError as error:
        if error.status_code == 503 and isinstance(error.payload, dict):
            return normalize_pipeline_status_response(error.payload)
        _raise_data_error(error)
    except APIClientError as error:
        _raise_data_error(error)
    return normalize_pipeline_status_response(response)


def parse_application_id(application_id: Any) -> int | None:
    if isinstance(application_id, bool):
        return None
    if isinstance(application_id, Integral):
        parsed_id = int(application_id)
    elif isinstance(application_id, str):
        value = application_id.strip()
        if not re.fullmatch(r"[0-9]+", value):
            return None
        parsed_id = int(value)
    else:
        return None
    return parsed_id if parsed_id > 0 else None


def _raise_data_error(error: APIClientError) -> None:
    if isinstance(error, APIUnavailableError):
        raise DataSourceUnavailableError(str(error)) from error
    if isinstance(error, APIResponseError) and error.status_code == 503:
        raise DataSourceUnavailableError(str(error)) from error
    if isinstance(error, APIResponseError):
        raise MalformedProviderResponseError(str(error)) from error
    raise DataAccessError(str(error)) from error


def get_api_health() -> dict[str, Any]:
    if is_mock_mode():
        return _mock_call(mock_provider.get_health)
    try:
        payload = _client().health()
    except APIClientError as error:
        _raise_data_error(error)
    if not isinstance(payload, dict) or "status" not in payload:
        raise MalformedProviderResponseError("The API returned malformed health data.")
    return payload


def get_applications_page(
    *,
    limit: int = 100,
    offset: int = 0,
    fields: list[str] | None = None,
    application_id: int | None = None,
    filter_field: str | None = None,
    filter_value: str | None = None,
) -> tuple[pd.DataFrame, int]:
    if is_mock_mode():
        return _mock_call(
            mock_provider.get_applications_page,
            limit=limit,
            offset=offset,
            fields=fields,
            application_id=application_id,
            filter_field=filter_field,
            filter_value=filter_value,
        )
    try:
        payload = _client().list_applications(
            limit=limit,
            offset=offset,
            fields=fields,
            application_id=application_id,
            filter_field=filter_field,
            filter_value=filter_value,
        )
    except APIClientError as error:
        _raise_data_error(error)
    items = payload.get("items") if isinstance(payload, dict) else None
    total = payload.get("total") if isinstance(payload, dict) else None
    if (
        not isinstance(items, list)
        or isinstance(total, bool)
        or not isinstance(total, int)
        or any(not isinstance(item, dict) for item in items)
    ):
        raise MalformedProviderResponseError(
            "The application API returned a malformed page."
        )
    return pd.DataFrame(items), total


def get_applications() -> pd.DataFrame:
    """Fetch one real, bounded page for legacy callers."""
    applications, _ = get_applications_page(limit=500, offset=0)
    return applications


def get_application_by_id(
    application_id: Any,
    applications: pd.DataFrame | None = None,
) -> ApplicationLookupResult:
    app_id = parse_application_id(application_id)
    if app_id is None:
        return ApplicationLookupResult(status="invalid_id")
    if is_mock_mode():
        frame, _ = _mock_call(
            mock_provider.get_applications_page, limit=1, offset=0, application_id=app_id
        )
        if frame.empty:
            return ApplicationLookupResult(status="not_found")
        return ApplicationLookupResult("found", frame.iloc[0].copy())
    if applications is not None:
        if not isinstance(applications, pd.DataFrame):
            raise MalformedProviderResponseError(
                "The supplied application records must be a pandas DataFrame."
            )
        if APPLICATION_ID_COLUMN not in applications.columns:
            return ApplicationLookupResult(status="unavailable")
        matches = applications.loc[
            pd.to_numeric(applications[APPLICATION_ID_COLUMN], errors="coerce")
            .eq(app_id)
            .fillna(False)
        ]
        if matches.empty:
            return ApplicationLookupResult(status="not_found")
        if len(matches) > 1:
            return ApplicationLookupResult(status="duplicate")
        return ApplicationLookupResult("found", matches.iloc[0].copy())

    try:
        payload = _client().get_application(app_id)
    except APIResponseError as error:
        if error.status_code == 404:
            return ApplicationLookupResult(status="not_found")
        if error.status_code == 409:
            return ApplicationLookupResult(status="duplicate")
        if error.status_code == 503:
            return ApplicationLookupResult(status="unavailable")
        raise MalformedProviderResponseError(str(error)) from error
    except APIClientError as error:
        _raise_data_error(error)

    application = payload.get("application") if isinstance(payload, dict) else None
    if not isinstance(application, dict):
        raise MalformedProviderResponseError(
            "The application API returned a malformed application."
        )
    return ApplicationLookupResult(
        status="found", application=pd.Series(application)
    )


def get_credit_risk_prediction(
    application_id: Any,
    *,
    include_explanation: bool = True,
) -> CreditRiskPrediction:
    parsed_id = parse_application_id(application_id)
    if parsed_id is None:
        return CreditRiskPrediction(
            status="invalid",
            message="A valid application ID is required for prediction lookup.",
        )
    if is_mock_mode():
        applications, _ = _mock_call(
            mock_provider.get_applications_page,
            limit=1,
            offset=0,
            application_id=parsed_id,
        )
        if applications.empty:
            return CreditRiskPrediction(
                status="not_found", message="Application was not found in synthetic data."
            )
        return _mock_call(
            lambda: normalize_prediction_response(
                mock_provider.get_prediction(
                    parsed_id, include_explanation=include_explanation
                )
            )
        )
    try:
        response = _client().predict(
            parsed_id, include_explanation=include_explanation
        )
    except APIResponseError as error:
        if error.status_code == 404:
            if (
                isinstance(error.payload, dict)
                and error.payload.get("status") == "no_prediction"
            ):
                return CreditRiskPrediction(
                    status="not_found", message="Application was not found."
                )
            return CreditRiskPrediction(
                status="invalid",
                message="The prediction API returned an unexpected not-found response.",
            )
        if error.status_code == 503 and isinstance(error.payload, dict):
            return normalize_prediction_response(error.payload)
        if error.status_code == 503:
            return CreditRiskPrediction(
                status="unavailable", message="Prediction service is unavailable."
            )
        if error.status_code == 422:
            return CreditRiskPrediction(
                status="invalid", message="Prediction input or execution was invalid."
            )
        if error.status_code >= 500:
            return CreditRiskPrediction(
                status="error", message="Prediction execution failed."
            )
        return CreditRiskPrediction(
            status="invalid", message="The prediction request was rejected."
        )
    except APIUnavailableError as error:
        _raise_data_error(error)
    except APIClientError as error:
        raise MalformedProviderResponseError(
            "The prediction API returned an invalid response."
        ) from error
    return normalize_prediction_response(response)


def _api_payload(call: Any, what: str) -> dict[str, Any]:
    """Call the API; return the JSON object or raise a DataAccessError."""
    if is_mock_mode():
        raise DataSourceUnavailableError(
            f"{what} requires the real API; mock mode does not supply it."
        )
    try:
        payload = call()
    except APIResponseError as error:
        if isinstance(error.payload, dict) and error.status_code in (404, 503):
            raise DataSourceUnavailableError(
                str(error.payload.get("message") or f"{what} is not available.")
            ) from error
        _raise_data_error(error)
    except APIClientError as error:
        _raise_data_error(error)
    if not isinstance(payload, dict):
        raise MalformedProviderResponseError(f"The {what} response is malformed.")
    return payload


def get_model_comparison() -> dict[str, Any]:
    """XGBoost vs LSTM on the same held-out applicants (saved artifact)."""
    return _api_payload(lambda: _client().model_comparison(), "Model comparison")


def get_stored_predictions(
    limit: int = 50,
    *,
    model: str | None = None,
    application_id: int | None = None,
) -> dict[str, Any]:
    """Predictions stored by the scorer for replayed (simulated) events."""
    return _api_payload(
        lambda: _client().stored_predictions(
            limit=limit, model=model, application_id=application_id
        ),
        "Stored predictions",
    )


def get_model_prediction(
    application_id: Any, model: str, *, include_explanation: bool = True
) -> dict[str, Any]:
    """Raw API prediction for one model (keeps reason/fallback fields)."""
    parsed_id = parse_application_id(application_id)
    if parsed_id is None:
        raise DataSourceUnavailableError("A valid application ID is required.")
    if model not in _MODEL_IDS:
        raise DataSourceUnavailableError(f"Unsupported model {model!r}.")
    return _api_payload(
        lambda: _client().model_prediction(
            parsed_id, model=model, include_explanation=include_explanation
        ),
        f"{_MODEL_IDS[model]} prediction",
    )


def get_model_info() -> dict[str, Any]:
    if is_mock_mode():
        return _mock_call(mock_provider.get_model_info)
    try:
        payload = _client().model_info()
    except APIClientError as error:
        _raise_data_error(error)
    if not isinstance(payload, dict):
        raise MalformedProviderResponseError("The model API returned malformed metadata.")
    return payload


def get_prediction_summary(split: str = "test") -> dict[str, Any]:
    if is_mock_mode():
        return _mock_call(mock_provider.get_prediction_summary, split)
    try:
        payload = _client().prediction_summary(split)
    except APIClientError as error:
        _raise_data_error(error)
    if not isinstance(payload, dict):
        raise MalformedProviderResponseError(
            "The model API returned a malformed prediction summary."
        )
    return payload


def get_overview_metrics(applications: pd.DataFrame | None = None) -> dict[str, Any]:
    del applications
    _, total = get_applications_page(
        limit=1, offset=0, fields=[APPLICATION_ID_COLUMN]
    )
    summary = get_prediction_summary()
    return {
        "total_applications": total,
        "prediction_count": summary["prediction_count"],
        "prediction_split": summary["split"],
        "predicted_outcomes": summary["predicted_outcomes"],
        "risk_distribution": summary["risk_distribution"],
        "risk_bands": summary["risk_bands"],
        "decision_threshold": summary["decision_threshold"],
        "source": summary["source"],
    }


def get_model_evaluation_results(split: str = "test") -> pd.DataFrame:
    if is_mock_mode():
        return _mock_call(mock_provider.get_model_evaluation_results, split)
    try:
        payload = _client().evaluation(split)
    except APIClientError as error:
        _raise_data_error(error)
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise MalformedProviderResponseError(
            "The evaluation API returned malformed metric rows."
        )
    results = pd.DataFrame(rows, columns=["model", "metric", "value"])
    results.attrs["split"] = payload.get("split")
    results.attrs["provenance"] = payload.get("provenance", {})
    results.attrs["confusion_matrix"] = payload.get("confusion_matrix")
    return results


def normalize_model_evaluation_results(
    results: pd.DataFrame | None,
) -> tuple[dict[str, dict[str, float | None]], dict[str, str], list[str]]:
    models = ("XGBoost", "LSTM")
    values = {model: {metric: None for metric in MODEL_METRICS} for model in models}
    supplied_models: set[str] = set()
    issues: list[str] = []
    if results is not None and not isinstance(results, pd.DataFrame):
        raise MalformedProviderResponseError(
            "Model-evaluation results must be a pandas DataFrame or None."
        )
    if results is None or results.empty:
        return values, {model: "Not available" for model in models}, issues
    required = {"model", "metric", "value"}
    missing = required.difference(results.columns)
    if missing:
        issues.append(
            "Evaluation results are missing required columns: "
            + ", ".join(sorted(missing))
            + ". Expected model, metric, and value."
        )
        return values, {model: "Invalid results" for model in models}, issues

    occurrences: Counter[tuple[str, str]] = Counter()
    parsed: dict[tuple[str, str], float | None] = {}
    for row in results.loc[:, ["model", "metric", "value"]].itertuples(index=False):
        model = _MODEL_IDS.get(_identifier(row.model))
        metric = _METRIC_IDS.get(_identifier(row.metric))
        if model is None or metric is None:
            issues.append(f"Unrecognized model or metric: {row.model!r}/{row.metric!r}.")
            continue
        supplied_models.add(model)
        key = (model, metric)
        occurrences[key] += 1
        try:
            value = float(row.value)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        parsed[key] = value if math.isfinite(value) and 0 <= value <= 1 else None

    for key, count in occurrences.items():
        if count > 1:
            parsed[key] = None
            issues.append(
                f"Duplicate evaluation rows for {key[0]} / {key[1]}; value marked N/A."
            )
        elif parsed[key] is None:
            issues.append(
                f"Invalid or missing value for {key[0]} / {key[1]}; "
                "expected a finite score from 0 to 1."
            )
        else:
            values[key[0]][key[1]] = parsed[key]

    statuses: dict[str, str] = {}
    for model in models:
        count = sum(value is not None for value in values[model].values())
        if model not in supplied_models:
            statuses[model] = "Not available"
        elif count == len(MODEL_METRICS):
            statuses[model] = "Available"
        elif count:
            statuses[model] = f"Partially available ({count}/{len(MODEL_METRICS)} metrics)"
        else:
            statuses[model] = "Invalid or incomplete results"
    provenance = results.attrs.get("provenance") if results is not None else None
    if (
        isinstance(provenance, Mapping)
        and provenance.get("lstm_available") is False
        and "LSTM" in supplied_models
    ):
        values["LSTM"] = {metric: None for metric in MODEL_METRICS}
        statuses["LSTM"] = "Invalid results"
        issues.append(
            "LSTM metric rows conflict with provenance stating LSTM is unavailable."
        )
    return values, statuses, issues


def model_comparison_validity(
    statuses: Mapping[str, str],
    split: str | None,
    provenance: Mapping[str, Any],
    *,
    synthetic: bool = False,
) -> tuple[bool, str]:
    """Decide whether the supplied model results support a direct comparison."""
    if synthetic or provenance.get("synthetic") is True:
        return (
            False,
            "Synthetic demo data does not contain trained-model evaluation results.",
        )
    if statuses.get("XGBoost") != "Available" or statuses.get("LSTM") != "Available":
        if statuses.get("XGBoost") == "Not available" and statuses.get("LSTM") == "Not available":
            return False, "No model evaluation results are available."
        if statuses.get("LSTM") == "Not available":
            return False, "Only XGBoost evaluation results are available; LSTM evaluation results are not provided by the API."
        if statuses.get("XGBoost") == "Not available":
            return False, "Only LSTM evaluation results are available; XGBoost results are unavailable."
        return False, "A direct comparison requires all supported metrics for both models."

    model_splits = provenance.get("model_splits")
    if isinstance(model_splits, Mapping):
        recorded = [model_splits.get(name) for name in ("XGBoost", "LSTM")]
        if any(value != split for value in recorded):
            return False, "The models use different or unrecorded evaluation splits."

    model_protocols = provenance.get("model_protocols")
    if isinstance(model_protocols, Mapping):
        xgb_protocol = model_protocols.get("XGBoost")
        lstm_protocol = model_protocols.get("LSTM")
        if not isinstance(xgb_protocol, Mapping) or not isinstance(lstm_protocol, Mapping):
            return False, "Model-specific evaluation protocols are incomplete."
        if _json_safe_protocol(xgb_protocol) != _json_safe_protocol(lstm_protocol):
            return False, "The models use incompatible evaluation protocols."

    target = provenance.get("target")
    definitions = provenance.get("metric_definitions")
    protocol = provenance.get("split_protocol")
    threshold = provenance.get("threshold")
    sample_count = provenance.get("n_samples")
    class_counts = provenance.get("class_counts")
    compatible = (
        split is not None
        and isinstance(target, Mapping)
        and target.get("name") == "TARGET"
        and type(target.get("positive_class")) is int
        and target.get("positive_class") == 1
        and target.get("positive_label") == "repayment difficulty"
        and target.get("probability_semantics") == "P(TARGET=1)"
        and isinstance(definitions, Mapping)
        and all(
            isinstance(definitions.get(key), str) and definitions[key].strip()
            for key in ("roc_auc", "pr_auc", "precision", "recall", "f1")
        )
        and isinstance(threshold, Real)
        and not isinstance(threshold, bool)
        and math.isfinite(float(threshold))
        and 0.0 <= float(threshold) <= 1.0
        and isinstance(sample_count, Integral)
        and not isinstance(sample_count, bool)
        and sample_count > 0
        and isinstance(class_counts, Mapping)
        and {"0", "1"}.issubset(class_counts)
        and all(
            isinstance(value, Integral) and not isinstance(value, bool) and value >= 0
            for value in class_counts.values()
        )
        and sum(class_counts.values()) == sample_count
        and isinstance(protocol, Mapping)
        and bool(protocol)
    )
    if not compatible:
        return False, "Evaluation protocol metadata is incomplete, so direct comparability cannot be confirmed."
    return (
        True,
        "Both models have complete results under the same reported split, population, target convention, metric definitions, and threshold.",
    )


def _json_safe_protocol(value: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize nested protocol metadata for reliable equality checks."""
    return {str(key): item for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
