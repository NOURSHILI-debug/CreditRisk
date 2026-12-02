from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import JSONResponse

from api.dependencies import get_state
from api.repository import DuplicateApplicationIdError
from api.schemas import ErrorResponse, PredictionResponse, PredictRequest
from api.service import (
    ApplicationNotFoundError,
    DataUnavailableError,
    InvalidModelOutputError,
    InvalidPredictionInputError,
    ModelUnavailableError,
    PredictionService,
)
from api.state import ApplicationState

router = APIRouter(tags=["predictions"])

ModelChoice = Literal["xgboost", "lstm"]
MODEL_QUERY = Query(
    default="xgboost",
    description=(
        "xgboost = live model on the application features; lstm = saved "
        "held-out batch score (no_prediction + XGBoost fallback when absent)."
    ),
)


def _error(
    state: ApplicationState,
    status_code: int,
    status: str,
    message: str,
    application_id: int | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=state.prediction_error(status, message, application_id),
    )


def _run(
    state: ApplicationState,
    operation: str,
    application_id: int | None,
    include_explanation: bool,
    *,
    features: dict | None = None,
    model: ModelChoice = "xgboost",
) -> PredictionResponse | JSONResponse:
    service = PredictionService(state)
    try:
        if model == "lstm":
            if operation != "id" or application_id is None:
                return _error(
                    state,
                    422,
                    "invalid",
                    "The LSTM serves saved batch scores by application_id only.",
                    application_id,
                )
            result = service.predict_lstm(application_id, include_explanation)
        elif operation == "id":
            assert application_id is not None
            result = service.predict_by_application_id(
                application_id, include_explanation
            )
        else:
            assert features is not None
            result = service.predict_by_features(
                features, include_explanation
            )
        return PredictionResponse.model_validate(result)
    except ApplicationNotFoundError as exc:
        return _error(state, 404, "no_prediction", str(exc), application_id)
    except ModelUnavailableError as exc:
        return _error(state, 503, "model_unavailable", str(exc), application_id)
    except DataUnavailableError as exc:
        return _error(state, 503, "unavailable", str(exc), application_id)
    except DuplicateApplicationIdError as exc:
        return _error(state, 409, "invalid", str(exc), application_id)
    except InvalidPredictionInputError as exc:
        return _error(state, 422, "invalid", str(exc), application_id)
    except InvalidModelOutputError as exc:
        return _error(state, 500, "invalid", str(exc), application_id)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Application not found."},
        409: {"model": ErrorResponse, "description": "Duplicate application ID."},
        422: {"model": ErrorResponse, "description": "Invalid input."},
        500: {"model": ErrorResponse, "description": "Invalid model output."},
        503: {"model": ErrorResponse, "description": "Model or data unavailable."},
    },
)
def predict(
    payload: PredictRequest,
    include_explanation: bool = Query(default=False),
    model: ModelChoice = MODEL_QUERY,
    state: ApplicationState = Depends(get_state),
) -> PredictionResponse | JSONResponse:
    if payload.application_id is not None:
        return _run(
            state,
            "id",
            payload.application_id,
            include_explanation,
            model=model,
        )
    return _run(
        state,
        "features",
        None,
        include_explanation,
        features=payload.features,
        model=model,
    )


@router.get(
    "/applications/{application_id}/prediction",
    response_model=PredictionResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Application not found."},
        409: {"model": ErrorResponse, "description": "Duplicate application ID."},
        422: {"model": ErrorResponse, "description": "Invalid input."},
        500: {"model": ErrorResponse, "description": "Invalid model output."},
        503: {"model": ErrorResponse, "description": "Model or data unavailable."},
    },
)
def application_prediction(
    application_id: int = Path(gt=0),
    include_explanation: bool = Query(default=False),
    model: ModelChoice = MODEL_QUERY,
    state: ApplicationState = Depends(get_state),
) -> PredictionResponse | JSONResponse:
    return _run(
        state,
        "id",
        application_id,
        include_explanation,
        model=model,
    )
