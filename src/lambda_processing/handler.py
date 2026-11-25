"""Process raw schema-v1 S3 events into stable one-row Parquet objects."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote_plus

import boto3
import pyarrow as pa
import pyarrow.parquet as pq

from ingestion.event_validator import validate_event

DATE_KEY_PATTERN = re.compile(r"^raw/date=(\d{4}-\d{2}-\d{2})/[^/]+\.json$")
SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
HASH_METADATA_KEY = b"payload_sha256"
SCHEMA_METADATA_KEY = b"schema_version"

PARQUET_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("event_timestamp", pa.string()),
        ("schema_version", pa.string()),
        ("SK_ID_CURR", pa.int64()),
        ("NAME_CONTRACT_TYPE", pa.string()),
        ("NAME_INCOME_TYPE", pa.string()),
        ("NAME_EDUCATION_TYPE", pa.string()),
        ("NAME_FAMILY_STATUS", pa.string()),
        ("NAME_HOUSING_TYPE", pa.string()),
        ("AMT_INCOME_TOTAL", pa.float64()),
        ("AMT_CREDIT", pa.float64()),
        ("AMT_ANNUITY", pa.float64()),
        ("AMT_GOODS_PRICE", pa.float64()),
        ("DAYS_BIRTH", pa.int64()),
        ("DAYS_EMPLOYED", pa.int64()),
        ("CNT_CHILDREN", pa.int64()),
        ("CNT_FAM_MEMBERS", pa.float64()),
    ]
)


def canonical_payload(event: Mapping[str, Any]) -> bytes:
    return json.dumps(
        event,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def payload_sha256(event: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_payload(event)).hexdigest()


def _log(status: str, **fields: Any) -> None:
    record = {"event": "lambda_parquet", "status": status}
    record.update(fields)
    print(json.dumps(record, sort_keys=True))


def _date_from_key(key: str) -> str | None:
    match = DATE_KEY_PATTERN.fullmatch(key)
    return match.group(1) if match else None


def _safe_id(value: Any) -> str | None:
    if isinstance(value, str) and value and SAFE_ID_PATTERN.fullmatch(value):
        return value
    return None


def _raw_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _event_id_from_raw(raw: bytes) -> str | None:
    try:
        value = json.loads(raw)
    except Exception:
        return None
    if not isinstance(value, dict):
        return None
    return _safe_id(value.get("event_id"))


def _object_exists(s3_client: Any, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        status = (
            getattr(exc, "response", {})
            .get("ResponseMetadata", {})
            .get("HTTPStatusCode")
        )
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    return True


def _existing_payload_hash(s3_client: Any, bucket: str, key: str) -> str | None:
    body = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
    metadata = pq.read_schema(pa.BufferReader(body)).metadata or {}
    value = metadata.get(HASH_METADATA_KEY)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def build_parquet_table(event: Mapping[str, Any]) -> pa.Table:
    values = {field.name: event.get(field.name) for field in PARQUET_SCHEMA}
    schema = PARQUET_SCHEMA.with_metadata(
        {SCHEMA_METADATA_KEY: b"schema-v1"}
    )
    return pa.Table.from_pylist([values], schema=schema)


def _write_parquet_bytes(event: Mapping[str, Any], digest: str) -> bytes:
    schema = PARQUET_SCHEMA.with_metadata(
        {
            SCHEMA_METADATA_KEY: b"schema-v1",
            HASH_METADATA_KEY: digest.encode("utf-8"),
        }
    )
    table = pa.Table.from_pylist(
        [{field.name: event.get(field.name) for field in PARQUET_SCHEMA}],
        schema=schema,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "event.parquet"
        pq.write_table(table, path)
        return path.read_bytes()


def _save_rejected(
    s3_client: Any,
    bucket: str,
    date: str,
    source_key: str,
    raw: bytes,
    reason: str,
    errors: list[str],
    **extra: Any,
) -> str:
    digest = _raw_hash(raw)
    identifier = _event_id_from_raw(raw) or digest
    key = f"rejected/date={date}/lambda-{identifier}-{digest[:12]}.json"
    if _object_exists(s3_client, bucket, key):
        return key
    payload = {
        "reason": reason,
        "errors": list(errors),
        "source_key": source_key,
        "raw": raw.decode("utf-8", errors="replace"),
    }
    payload.update(extra)
    s3_client.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return key


def _is_object_created(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get("eventSource") != "aws:s3":
        return False
    return str(record.get("eventName", "")).startswith("ObjectCreated:")


def _process_record(record: Any, s3_client: Any, bucket: str) -> str:
    if not _is_object_created(record):
        return "ignored_event"

    object_data = record.get("s3", {}).get("object", {})
    source_key = unquote_plus(str(object_data.get("key", "")))
    date = _date_from_key(source_key)
    if date is None:
        return "ignored_key"

    raw = s3_client.get_object(Bucket=bucket, Key=source_key)["Body"].read()
    result = validate_event(raw)
    if not result.valid:
        _save_rejected(
            s3_client,
            bucket,
            date,
            source_key,
            raw,
            "validation_failed",
            result.errors,
        )
        return "rejected_invalid"

    event = result.event or {}
    event_id = str(event["event_id"])
    digest = payload_sha256(event)
    output_key = f"processed/date={date}/{event_id}.parquet"

    if _object_exists(s3_client, bucket, output_key):
        existing_hash = _existing_payload_hash(s3_client, bucket, output_key)
        if existing_hash == digest:
            return "skipped_existing"
        _save_rejected(
            s3_client,
            bucket,
            date,
            source_key,
            raw,
            "duplicate_conflict",
            [f"event_id {event_id} already has a different canonical payload"],
            output_key=output_key,
            payload_sha256=digest,
            existing_payload_sha256=existing_hash,
        )
        return "rejected_conflict"

    body = _write_parquet_bytes(event, digest)
    s3_client.put_object(
        Bucket=bucket,
        Key=output_key,
        Body=body,
        ContentType="application/vnd.apache.parquet",
    )
    return "processed"


def lambda_handler(event: Any, context: Any = None, s3_client: Any = None) -> dict[str, int]:
    bucket = os.environ.get("CREDIT_RISK_BUCKET")
    if not bucket:
        raise RuntimeError("CREDIT_RISK_BUCKET is not set")
    client = s3_client or boto3.client("s3")
    records = event.get("Records", []) if isinstance(event, dict) else []

    counts = {
        "processed": 0,
        "skipped_existing": 0,
        "rejected_invalid": 0,
        "rejected_conflict": 0,
        "ignored": 0,
        "failed": 0,
    }

    for record in records:
        try:
            status = _process_record(record, client, bucket)
            if status.startswith("ignored"):
                counts["ignored"] += 1
            elif status in counts:
                counts[status] += 1
            _log(status, records=len(records))
        except Exception as exc:
            counts["failed"] += 1
            _log("failed", error_type=type(exc).__name__, records=len(records))

    _log("summary", **counts)
    return counts
