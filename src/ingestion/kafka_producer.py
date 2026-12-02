"""Replay application_train.csv rows into Kafka as schema-v1 events."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

SCHEMA_VERSION = "schema-v1"
DEFAULT_TOPIC = "loan-applications"
DEFAULT_BOOTSTRAP_SERVERS = "localhost:19092"
SIMULATED_START = datetime(2026, 11, 11, 10, 15, 30, tzinfo=timezone.utc)
TIMESTAMP_STEP = timedelta(seconds=3)

FEATURE_FIELDS = (
    "NAME_CONTRACT_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
)
INTEGER_FIELDS = ("SK_ID_CURR", "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_CHILDREN")


def _clean_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _event_timestamp(event_index: int) -> str:
    moment = SIMULATED_START + TIMESTAMP_STEP * event_index
    return moment.isoformat().replace("+00:00", "Z")


def _event_id(sk_id: Any) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"credit-risk:{SCHEMA_VERSION}:{sk_id}"))


def build_event(row: Mapping[str, Any], event_index: int) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event_id": _event_id(row.get("SK_ID_CURR")),
        "event_timestamp": _event_timestamp(event_index),
        "schema_version": SCHEMA_VERSION,
    }
    for field in ("SK_ID_CURR", *FEATURE_FIELDS):
        value = _clean_value(row.get(field))
        if field in INTEGER_FIELDS and value is not None:
            value = int(value)
        event[field] = value
    return event


def make_invalid_event(
    event: Mapping[str, Any], rng: random.Random
) -> dict[str, Any]:
    invalid = dict(event)
    reason = rng.choice(("missing_sk_id", "bad_timestamp"))
    if reason == "missing_sk_id":
        invalid.pop("SK_ID_CURR", None)
    else:
        invalid["event_timestamp"] = "11/11/2026 10:15"
    return invalid


def should_make_invalid(rng: random.Random, bad_ratio: float) -> bool:
    return bad_ratio > 0 and rng.random() < bad_ratio


class DeliveryTracker:
    def __init__(self) -> None:
        self.delivered = 0
        self.failed = 0

    def callback(self, err: Any, msg: Any) -> None:
        if err is not None:
            self.failed += 1
        else:
            self.delivered += 1


def read_ids_file(path: str | Path) -> list[int]:
    """Read applicant ids from a CSV with SK_ID_CURR or one id per line."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").splitlines()
    if text and "SK_ID_CURR" in text[0]:
        frame = pd.read_csv(path, usecols=["SK_ID_CURR"])
        values = frame["SK_ID_CURR"].tolist()
    else:
        values = [line.strip() for line in text if line.strip()]
    ids: list[int] = []
    seen: set[int] = set()
    for value in values:
        identifier = int(value)
        if identifier not in seen:
            seen.add(identifier)
            ids.append(identifier)
    return ids


def read_applications(
    csv_path: str | Path, limit: int, ids: list[int] | None = None
) -> list[dict[str, Any]]:
    """Read replay rows. Only the 13 event fields + SK_ID_CURR; never TARGET."""
    allowed = {"SK_ID_CURR", *FEATURE_FIELDS}
    if not ids:
        frame = pd.read_csv(
            csv_path,
            usecols=lambda column: column in allowed,
            nrows=limit,
        )
        return frame.to_dict(orient="records")
    wanted = ids[:limit]
    frame = pd.read_csv(csv_path, usecols=lambda column: column in allowed)
    frame = frame.loc[frame["SK_ID_CURR"].isin(wanted)]
    order = {identifier: index for index, identifier in enumerate(wanted)}
    frame = frame.assign(_order=frame["SK_ID_CURR"].map(order)).sort_values("_order")
    return frame.drop(columns="_order").to_dict(orient="records")


def create_producer(bootstrap_servers: str = DEFAULT_BOOTSTRAP_SERVERS) -> Any:
    from confluent_kafka import Producer

    return Producer({"bootstrap.servers": bootstrap_servers})


def produce_events(
    rows: Iterable[Mapping[str, Any]],
    producer: Any,
    topic: str,
    delay: float,
    bad_ratio: float,
    tracker: DeliveryTracker,
    rng: random.Random | None = None,
) -> int:
    rng = rng or random.Random()
    invalid_on_purpose = 0
    for event_index, row in enumerate(rows):
        event = build_event(row, event_index)
        if should_make_invalid(rng, bad_ratio):
            event = make_invalid_event(event, rng)
            invalid_on_purpose += 1
        key = event.get("SK_ID_CURR")
        payload = json.dumps(event, allow_nan=False).encode("utf-8")
        try:
            producer.produce(
                topic,
                key=str(key).encode("utf-8") if key is not None else None,
                value=payload,
                on_delivery=tracker.callback,
            )
            producer.poll(0)
        except Exception:
            tracker.failed += 1
        if delay > 0:
            time.sleep(delay)
    producer.flush()
    return invalid_on_purpose


def produce_invalid_events(
    rows: Iterable[Mapping[str, Any]],
    producer: Any,
    topic: str,
    tracker: DeliveryTracker,
) -> int:
    """Send deliberately invalid copies (bad timestamp) to exercise the DLQ."""
    sent = 0
    for index, row in enumerate(rows):
        event = build_event(row, index)
        event["event_timestamp"] = "not-a-timestamp"
        event["event_id"] = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"credit-risk:invalid-demo:{event.get('SK_ID_CURR')}")
        )
        producer.produce(
            topic,
            key=str(event.get("SK_ID_CURR")).encode("utf-8"),
            value=json.dumps(event, allow_nan=False).encode("utf-8"),
            on_delivery=tracker.callback,
        )
        producer.poll(0)
        sent += 1
    producer.flush()
    return sent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--bad-ratio", type=float, default=0.0)
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Replay only these applicant ids (CSV with SK_ID_CURR or one per line).",
    )
    parser.add_argument(
        "--invalid-count",
        type=int,
        default=0,
        help="Additionally send this many deliberately invalid events (for the DLQ demo).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    if args.delay < 0:
        parser.error("--delay must be zero or greater")
    if not 0 <= args.bad_ratio <= 1:
        parser.error("--bad-ratio must be between 0 and 1")

    if args.invalid_count < 0:
        parser.error("--invalid-count must be zero or greater")

    ids = read_ids_file(args.ids_file) if args.ids_file else None
    rows = read_applications(args.csv, args.limit, ids=ids)
    producer = create_producer()
    tracker = DeliveryTracker()
    print("Simulated streaming (historical replay): replaying", len(rows), "applications")
    invalid_on_purpose = produce_events(
        rows,
        producer,
        DEFAULT_TOPIC,
        args.delay,
        args.bad_ratio,
        tracker,
    )
    if args.invalid_count and rows:
        invalid_on_purpose += produce_invalid_events(
            rows[: args.invalid_count], producer, DEFAULT_TOPIC, tracker
        )
    print(
        "Summary: "
        f"sent={tracker.delivered}, "
        f"failed={tracker.failed}, "
        f"invalid_on_purpose={invalid_on_purpose}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
