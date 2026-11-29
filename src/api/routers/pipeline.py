from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from api.dependencies import get_state
from api.schemas import PipelineStatusResponse
from api.state import ApplicationState
from monitoring.pipeline_status import get_pipeline_status

router = APIRouter(tags=["pipeline"])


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
    payload = get_pipeline_status(state.pipeline_status_reader)
    if payload["status"] == "unavailable":
        return JSONResponse(status_code=503, content=payload)
    return PipelineStatusResponse(**payload)
