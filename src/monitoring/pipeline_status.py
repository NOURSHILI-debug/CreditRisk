from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

RAW_KEY_PATTERN = re.compile(r"^raw/date=\d{4}-\d{2}-\d{2}/[^/]+\.json$")
PROCESSED_KEY_PATTERN = re.compile(
    r"^processed/date=\d{4}-\d{2}-\d{2}/[^/]+\.parquet$"
)
REJECTED_KEY_PATTERN = re.compile(
    r"^rejected/date=\d{4}-\d{2}-\d{2}/[^/]+\.json$"
)
PREDICTIONS_KEY_PATTERN = re.compile(
    r"^predictions/date=\d{4}-\d{2}-\d{2}/[^/]+\.json$"
)
SOURCE = "simulated_streaming"
BUCKET_ENV = "CREDIT_RISK_BUCKET"
RECENT_OBJECTS_TO_READ = 6
DEFAULT_LAKE_DIR = Path(__file__).resolve().parents[2] / "local_lake"


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unavailable(message: str, generated_at: str | None = None) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "counts": {
            "raw": None,
            "processed": None,
            "rejected": None,
            "predictions": None,
        },
        "last_event_timestamp": None,
        "error_count": None,
        "source": SOURCE,
        "generated_at": generated_at or _utc_timestamp(),
        "message": message,
    }


@dataclass(frozen=True)
class LocalStatusReader:
    base_dir: Path

    def list_keys(self) -> list[str]:
        if not self.base_dir.exists():
            raise FileNotFoundError(f"Storage directory {self.base_dir} does not exist.")
        return [
            str(path.relative_to(self.base_dir)).replace("\\", "/")
            for path in self.base_dir.rglob("*")
            if path.is_file()
        ]

    def read(self, key: str) -> bytes:
        return (self.base_dir / key).read_bytes()


@dataclass(frozen=True)
class S3StatusReader:
    bucket: str
    client: Any | None = None

    @property
    def s3_client(self) -> Any:
        if self.client is None:
            import boto3

            return boto3.client("s3", region_name="us-east-1")
        return self.client

    def list_keys(self) -> list[str]:
        paginator = self.s3_client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket):
            for item in page.get("Contents", []):
                key = item.get("Key")
                if isinstance(key, str):
                    keys.append(key)
        return keys

    def read(self, key: str) -> bytes:
        response = self.s3_client.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read()

    def list_objects(self) -> list[tuple[str, float]]:
        """(key, last-modified epoch seconds) from the listing; no object reads."""
        paginator = self.s3_client.get_paginator("list_objects_v2")
        objects: list[tuple[str, float]] = []
        for page in paginator.paginate(Bucket=self.bucket):
            for item in page.get("Contents", []):
                key = item.get("Key")
                modified = item.get("LastModified")
                if isinstance(key, str):
                    stamp = modified.timestamp() if hasattr(modified, "timestamp") else 0.0
                    objects.append((key, stamp))
        return objects


def make_reader(
    storage: str | None = None,
    *,
    bucket: str | None = None,
    base_dir: Path | str | None = None,
) -> LocalStatusReader | S3StatusReader:
    resolved_storage = storage or ("s3" if os.getenv(BUCKET_ENV) else "local")
    if resolved_storage == "s3":
        resolved_bucket = bucket or os.getenv(BUCKET_ENV)
        if not resolved_bucket:
            raise ValueError(f"{BUCKET_ENV} is not set")
        import boto3
        from botocore.config import Config

        # One shared (thread-safe) client instead of a new client per object,
        # with enough connections for the parallel timestamp reads.
        return S3StatusReader(
            bucket=resolved_bucket,
            client=boto3.client(
                "s3",
                region_name="us-east-1",
                config=Config(max_pool_connections=32),
            ),
        )
    if resolved_storage != "local":
        raise ValueError("Pipeline status storage must be 's3' or 'local'.")
    resolved_dir = Path(base_dir) if base_dir is not None else DEFAULT_LAKE_DIR
    return LocalStatusReader(base_dir=resolved_dir)


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _timestamp_from_mapping(payload: Mapping[str, Any]) -> datetime | None:
    return _parse_timestamp(payload.get("event_timestamp"))


def _timestamp_from_rejection(payload: Mapping[str, Any]) -> datetime | None:
    raw = payload.get("raw")
    if not isinstance(raw, str):
        return None
    try:
        event = json.loads(raw)
    except ValueError:
        return None
    return _timestamp_from_mapping(event) if isinstance(event, dict) else None


def _timestamp_from_parquet(body: bytes) -> datetime | None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(pa.BufferReader(body), columns=["event_timestamp"])
        value = table.column("event_timestamp")[0].as_py()
    except Exception:
        return None
    return _parse_timestamp(value)


def _format_timestamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_status(reader: Any) -> dict[str, Any]:
    generated_at = _utc_timestamp()
    modified: dict[str, float] | None = None
    try:
        if hasattr(reader, "list_objects"):
            objects = reader.list_objects()
            keys = [key for key, _ in objects]
            modified = dict(objects)
        else:
            keys = reader.list_keys()
    except Exception as exc:
        return _unavailable(
            f"Pipeline storage is unavailable ({type(exc).__name__}).", generated_at
        )

    raw_keys = [key for key in keys if RAW_KEY_PATTERN.fullmatch(key)]
    processed_keys = [key for key in keys if PROCESSED_KEY_PATTERN.fullmatch(key)]
    rejected_keys = [key for key in keys if REJECTED_KEY_PATTERN.fullmatch(key)]
    prediction_keys = [
        key for key in keys if PREDICTIONS_KEY_PATTERN.fullmatch(key)
    ]
    if not raw_keys and not processed_keys and not rejected_keys:
        return _unavailable("No pipeline data is available.", generated_at)

    raw_set = set(raw_keys)
    processed_set = set(processed_keys)

    def moment_for(key: str) -> datetime | None:
        try:
            body = reader.read(key)
        except Exception:
            return None
        if key in processed_set:
            return _timestamp_from_parquet(body)
        try:
            payload = json.loads(body)
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if key in raw_set:
            return _timestamp_from_mapping(payload)
        return _timestamp_from_rejection(payload)

    keys_to_read = raw_keys + rejected_keys + processed_keys
    if modified is not None and len(keys_to_read) > RECENT_OBJECTS_TO_READ:
        # Reading every object is slow on S3 (~1 s per request); the newest
        # writes carry the latest replayed event, so read only those.
        keys_to_read = sorted(
            keys_to_read, key=lambda key: modified.get(key, 0.0), reverse=True
        )[:RECENT_OBJECTS_TO_READ]
    with ThreadPoolExecutor(max_workers=max(1, min(32, len(keys_to_read)))) as pool:
        moments = [
            moment for moment in pool.map(moment_for, keys_to_read) if moment is not None
        ]

    last_event_timestamp = _format_timestamp(max(moments)) if moments else None
    return {
        "status": "available",
        "counts": {
            "raw": len(raw_keys),
            "processed": len(processed_keys),
            "rejected": len(rejected_keys),
            "predictions": len(prediction_keys),
        },
        "last_event_timestamp": last_event_timestamp,
        "error_count": len(rejected_keys),
        "source": SOURCE,
        "generated_at": generated_at,
        "message": "Pipeline counts come from the simulated streaming lake.",
    }


def get_pipeline_status(reader: Any | None = None) -> dict[str, Any]:
    if reader is not None:
        return build_status(reader)
    try:
        resolved_reader = make_reader()
    except Exception as exc:
        return _unavailable(f"Pipeline storage is not configured ({type(exc).__name__}).")
    return build_status(resolved_reader)
