"""Stored predictions produced by the local scorer for replayed events."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse

from api.dependencies import get_state
from api.schemas import StoredPredictionsResponse
from api.state import ApplicationState
from storage.prediction_store import (
    SIMULATED_LABEL,
    SIMULATED_SOURCE,
    flatten_records,
    read_documents_by_key,
)

router = APIRouter(tags=["predictions"])
CACHE_SECONDS = 10.0
BACKGROUND_MAX_AGE_SECONDS = 30.0
MAX_EVENTS = 500


def refresh_documents(state: ApplicationState) -> list[dict[str, Any]]:
    """List keys and read only documents not seen before.

    Stored prediction documents are written once per event and never
    rewritten (the scorer is idempotent), so a per-key cache is safe.
    """
    cache = state.prediction_feed_cache.setdefault("feed", {})
    store = state.prediction_store
    if cache.get("store") is not store:
        cache.clear()
        cache["store"] = store
    by_key: dict[str, dict[str, Any]] = cache.setdefault("by_key", {})
    keys = sorted(store.list_keys(), reverse=True)[:MAX_EVENTS]
    missing = [key for key in keys if key not in by_key]
    for key, document in zip(missing, read_documents_by_key(store, missing)):
        if document is not None:
            by_key[key] = document
    documents = [by_key[key] for key in keys if key in by_key]
    cache.update({"documents": documents, "refreshed": time.monotonic()})
    return documents


def _load_documents(state: ApplicationState) -> list[dict[str, Any]]:
    cache = state.prediction_feed_cache.get("feed") or {}
    max_age = (
        BACKGROUND_MAX_AGE_SECONDS
        if state.prediction_feed_cache.get("background_refresh")
        else CACHE_SECONDS
    )
    if (
        cache.get("store") is state.prediction_store
        and "documents" in cache
        and time.monotonic() - cache.get("refreshed", 0.0) < max_age
    ):
        return cache["documents"]
    return refresh_documents(state)


@router.get(
    "/predictions",
    response_model=StoredPredictionsResponse,
    responses={503: {"model": StoredPredictionsResponse}},
)
def stored_predictions(
    limit: int = Query(default=50, ge=1, le=500),
    application_id: int | None = Query(default=None, gt=0),
    model: str | None = Query(default=None, pattern="^(xgboost|lstm)$"),
    state: ApplicationState = Depends(get_state),
) -> StoredPredictionsResponse | JSONResponse:
    base = {
        "source": SIMULATED_SOURCE,
        "label": SIMULATED_LABEL,
        "location": getattr(state.prediction_store, "location", None),
    }
    if state.prediction_store is None:
        return JSONResponse(
            status_code=503,
            content={
                **base,
                "status": "unavailable",
                "event_count": 0,
                "total_records": 0,
                "items": [],
                "message": "Prediction storage is not configured.",
            },
        )
    try:
        documents = _load_documents(state)
    except Exception as exc:  # noqa: BLE001 - storage errors become 503
        return JSONResponse(
            status_code=503,
            content={
                **base,
                "status": "unavailable",
                "event_count": 0,
                "total_records": 0,
                "items": [],
                "message": f"Prediction storage is unavailable ({type(exc).__name__}).",
            },
        )
    rows = flatten_records(documents)
    if application_id is not None:
        rows = [row for row in rows if row.get("application_id") == application_id]
    if model is not None:
        rows = [
            row for row in rows if str(row.get("model_name", "")).lower() == model
        ]
    message = (
        "Predictions stored by the scorer for replayed events."
        if documents
        else "No stored predictions yet. Replay events and run the scorer."
    )
    return StoredPredictionsResponse(
        **base,
        status="available",
        event_count=len(documents),
        total_records=len(rows),
        items=rows[:limit],
        message=message,
    )
