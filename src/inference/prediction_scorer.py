"""Score new processed events and store the predictions (idempotent).

Simulated streaming (historical replay): events replayed through Kafka land in
``raw/``, the Lambda (or the local runner) writes ``processed/`` Parquet, and
this scorer turns every processed event that has no stored prediction yet into
``predictions/date=YYYY-MM-DD/<event_id>.json`` with one record per model:

* XGBoost: live model on the applicant's full application record (joined by
  ``SK_ID_CURR``; the event carries 13 fields, TARGET is never read), plus the
  top contributing features from XGBoost ``pred_contribs``.
* LSTM: saved held-out batch score, or ``no_prediction`` with a reason.

Usage (from the repository root):

    python src/inference/prediction_scorer.py --storage s3
    python src/inference/prediction_scorer.py --storage local --watch 15
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage.prediction_store import (  # noqa: E402
    SIMULATED_LABEL,
    SIMULATED_SOURCE,
    existing_event_ids,
    make_prediction_store,
    prediction_key,
)

LOGGER = logging.getLogger("prediction_scorer")
PROCESSED_KEY = re.compile(
    r"^processed/date=(\d{4}-\d{2}-\d{2})/([A-Za-z0-9._-]+)\.parquet$"
)
TOP_FEATURES = 5


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_processed_event(body: bytes) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(
        pa.BufferReader(body),
        columns=["event_id", "event_timestamp", "SK_ID_CURR"],
    )
    rows = table.to_pylist()
    if len(rows) != 1:
        raise ValueError(f"expected one row per processed event, got {len(rows)}")
    return rows[0]


def _xgboost_record(service: Any, application_id: int) -> dict[str, Any]:
    from api.service import (
        ApplicationNotFoundError,
        DataUnavailableError,
        InvalidPredictionInputError,
        ModelUnavailableError,
    )

    timestamp = utc_now()
    try:
        result = service.predict_by_application_id(
            application_id, include_explanation=True
        )
    except ApplicationNotFoundError:
        return {
            "application_id": application_id,
            "prediction_timestamp": timestamp,
            "default_risk_probability": None,
            "model_name": "XGBoost",
            "model_version": service.state.model_version or "unknown",
            "status": "no_prediction",
            "risk_level": None,
            "reason": "application_not_found",
            "threshold": service.state.decision_threshold,
            "top_features": None,
        }
    except (ModelUnavailableError, DataUnavailableError, InvalidPredictionInputError) as exc:
        return {
            "application_id": application_id,
            "prediction_timestamp": timestamp,
            "default_risk_probability": None,
            "model_name": "XGBoost",
            "model_version": service.state.model_version or "unknown",
            "status": "model_unavailable",
            "risk_level": None,
            "reason": type(exc).__name__,
            "threshold": service.state.decision_threshold,
            "top_features": None,
        }
    explanation = result.get("explanation") or {}
    top = [
        {
            "feature": item.get("raw_feature") or item.get("feature"),
            "contribution": item.get("shap_value"),
            "effect": item.get("effect"),
        }
        for item in (explanation.get("top_features") or [])[:TOP_FEATURES]
    ]
    return {
        "application_id": application_id,
        "prediction_timestamp": result.get("prediction_timestamp") or timestamp,
        "default_risk_probability": result.get("probability"),
        "model_name": result.get("model_name") or "XGBoost",
        "model_version": result.get("model_version") or "unknown",
        "status": result.get("status"),
        "risk_level": result.get("risk_level"),
        "reason": None,
        "threshold": result.get("threshold"),
        "top_features": top or None,
    }


def _lstm_record(state: Any, application_id: int) -> dict[str, Any]:
    from inference.predictor import RISK_BANDS

    timestamp = utc_now()
    store = state.lstm_scores
    if store is None:
        return {
            "application_id": application_id,
            "prediction_timestamp": timestamp,
            "default_risk_probability": None,
            "model_name": "LSTM",
            "model_version": "unknown",
            "status": "model_unavailable",
            "risk_level": None,
            "reason": "lstm_scores_not_configured",
            "threshold": None,
            "top_features": None,
        }
    result = store.lookup(
        application_id,
        low_upper=RISK_BANDS["low_upper"],
        medium_upper=RISK_BANDS["medium_upper"],
    )
    return {
        "application_id": application_id,
        "prediction_timestamp": timestamp,
        "default_risk_probability": result["probability"],
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "status": result["status"],
        "risk_level": result["risk_level"],
        "reason": result["reason"],
        "threshold": result["threshold"],
        "top_features": None,
    }


def build_model_scorer(state: Any) -> Callable[[int], list[dict[str, Any]]]:
    from api.service import PredictionService

    service = PredictionService(state)

    def score(application_id: int) -> list[dict[str, Any]]:
        return [
            _xgboost_record(service, application_id),
            _lstm_record(state, application_id),
        ]

    return score


def score_new_events(
    reader: Any,
    store: Any,
    score: Callable[[int], list[dict[str, Any]]],
    *,
    limit: int | None = None,
) -> dict[str, int]:
    """Score processed events without a stored prediction. Returns counts."""
    counts = {"processed_seen": 0, "scored": 0, "skipped_existing": 0, "failed": 0}
    done = existing_event_ids(store)
    for key in sorted(reader.list_keys()):
        match = PROCESSED_KEY.fullmatch(key)
        if match is None:
            continue
        counts["processed_seen"] += 1
        event_date, event_id = match.group(1), match.group(2)
        if event_id in done:
            counts["skipped_existing"] += 1
            continue
        if limit is not None and counts["scored"] >= limit:
            continue
        try:
            event = read_processed_event(reader.read(key))
            application_id = int(event["SK_ID_CURR"])
            document = {
                "event_id": event_id,
                "application_id": application_id,
                "event_timestamp": event.get("event_timestamp"),
                "scored_at": utc_now(),
                "source": SIMULATED_SOURCE,
                "label": SIMULATED_LABEL,
                "source_key": key,
                "predictions": score(application_id),
            }
            store.put(
                prediction_key(event_date, event_id),
                json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            done.add(event_id)
            counts["scored"] += 1
        except Exception as exc:  # noqa: BLE001 - keep scoring other events
            counts["failed"] += 1
            LOGGER.error("score_failed key=%s error_type=%s", key, type(exc).__name__)
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--storage", choices=("s3", "local"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--watch",
        type=float,
        default=0.0,
        help="Poll interval in seconds (0 = score once and exit).",
    )
    parser.add_argument("--max-polls", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    from api.config import Settings
    from api.state import build_state
    from monitoring.pipeline_status import make_reader

    reader = make_reader(args.storage)
    store = make_prediction_store(args.storage)
    print(f"{SIMULATED_LABEL}: scoring processed events from {getattr(store, 'location', '?')}")
    state = build_state(Settings.from_env())
    if not state.model_loaded or not state.data_available:
        print("XGBoost model or application data is unavailable; XGBoost records will say so.")
    score = build_model_scorer(state)

    polls = 0
    while True:
        counts = score_new_events(reader, store, score, limit=args.limit)
        polls += 1
        print("Summary: " + ", ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        if args.watch <= 0 or (args.max_polls is not None and polls >= args.max_polls):
            break
        time.sleep(args.watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
