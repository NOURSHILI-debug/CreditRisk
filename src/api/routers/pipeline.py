from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from api.dependencies import get_state
from api.schemas import PipelineStatusResponse
from api.state import ApplicationState
from monitoring.pipeline_status import get_pipeline_status

router = APIRouter(tags=["pipeline"])
STATUS_CACHE_SECONDS = 5.0
# When the background refresher runs (S3 mode) it renews the cache every few
# seconds, so requests may use a slightly older snapshot instead of blocking.
BACKGROUND_MAX_AGE_SECONDS = 30.0


def refresh_pipeline_status(state: ApplicationState) -> dict[str, Any]:
    payload = get_pipeline_status(state.pipeline_status_reader)
    state.prediction_feed_cache["pipeline"] = (
        payload,
        state.pipeline_status_reader,
        time.monotonic(),
    )
    return payload


def cached_pipeline_status(state: ApplicationState) -> dict[str, Any]:
    entry = state.prediction_feed_cache.get("pipeline")
    max_age = (
        BACKGROUND_MAX_AGE_SECONDS
        if state.prediction_feed_cache.get("background_refresh")
        else STATUS_CACHE_SECONDS
    )
    if (
        entry is not None
        and entry[1] is state.pipeline_status_reader
        and time.monotonic() - entry[2] < max_age
    ):
        return entry[0]
    return refresh_pipeline_status(state)


@router.get(
    "/pipeline/status",
    response_model=PipelineStatusResponse,
    responses={
        503: {
            "model": PipelineStatusResponse,
            "description": "Pipeline status is unavailable.",
        }
    },
)
def pipeline_status(
    state: ApplicationState = Depends(get_state),
) -> PipelineStatusResponse | JSONResponse:
    payload = cached_pipeline_status(state)
    if payload["status"] == "unavailable":
        return JSONResponse(status_code=503, content=payload)
    return PipelineStatusResponse(**payload)
