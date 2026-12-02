"""Stored predictions for replayed (simulated streaming) application events.

One JSON object per processed event, keyed by event id, so re-running the
scorer is idempotent:

    predictions/date=YYYY-MM-DD/<event_id>.json

Each object holds one record per model with the contract fields
``application_id``, ``prediction_timestamp``, ``default_risk_probability``,
``model_name``, ``model_version`` and ``status``.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from project_paths import PROJECT_ROOT

PREDICTIONS_PREFIX = "predictions/"
PREDICTION_KEY_PATTERN = re.compile(
    r"^predictions/date=(\d{4}-\d{2}-\d{2})/([A-Za-z0-9._-]+)\.json$"
)
BUCKET_ENV = "CREDIT_RISK_BUCKET"
DEFAULT_LAKE_DIR = PROJECT_ROOT / "local_lake"
SIMULATED_SOURCE = "simulated_streaming"
SIMULATED_LABEL = "Simulated streaming (historical replay)"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def prediction_key(event_date: str, event_id: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", event_date):
        raise ValueError("event_date must be YYYY-MM-DD")
    if not _SAFE_ID.fullmatch(event_id):
        raise ValueError("event_id contains unsafe characters")
    return f"{PREDICTIONS_PREFIX}date={event_date}/{event_id}.json"


def event_id_from_key(key: str) -> str | None:
    match = PREDICTION_KEY_PATTERN.fullmatch(key)
    return match.group(2) if match else None


@dataclass(frozen=True)
class LocalPredictionStore:
    base_dir: Path

    @property
    def location(self) -> str:
        return "local_lake"

    def list_keys(self) -> list[str]:
        root = self.base_dir / PREDICTIONS_PREFIX
        if not root.exists():
            return []
        return [
            str(path.relative_to(self.base_dir)).replace("\\", "/")
            for path in root.rglob("*.json")
            if path.is_file()
        ]

    def read(self, key: str) -> bytes:
        return (self.base_dir / key).read_bytes()

    def put(self, key: str, body: bytes) -> None:
        path = self.base_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(body)
        temporary.replace(path)


@dataclass(frozen=True)
class S3PredictionStore:
    bucket: str
    client: Any | None = None

    @property
    def location(self) -> str:
        return f"s3://{self.bucket}"

    @property
    def s3(self) -> Any:
        if self.client is not None:
            return self.client
        import boto3

        return boto3.client("s3", region_name="us-east-1")

    def list_keys(self) -> list[str]:
        paginator = self.s3.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=PREDICTIONS_PREFIX):
            for item in page.get("Contents", []):
                key = item.get("Key")
                if isinstance(key, str):
                    keys.append(key)
        return keys

    def read(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, body: bytes) -> None:
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )


def make_prediction_store(
    storage: str | None = None,
    *,
    bucket: str | None = None,
    base_dir: str | Path | None = None,
) -> LocalPredictionStore | S3PredictionStore:
    resolved = storage or ("s3" if (bucket or os.getenv(BUCKET_ENV)) else "local")
    if resolved == "s3":
        name = bucket or os.getenv(BUCKET_ENV)
        if not name:
            raise ValueError(f"{BUCKET_ENV} is not set")
        import boto3
        from botocore.config import Config

        return S3PredictionStore(
            bucket=name,
            client=boto3.client(
                "s3", region_name="us-east-1", config=Config(max_pool_connections=32)
            ),
        )
    if resolved != "local":
        raise ValueError("Prediction storage must be 's3' or 'local'.")
    return LocalPredictionStore(Path(base_dir) if base_dir else DEFAULT_LAKE_DIR)


def existing_event_ids(store: Any) -> set[str]:
    return {
        event_id
        for event_id in (event_id_from_key(key) for key in store.list_keys())
        if event_id is not None
    }


def _read_document(store: Any, key: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(store.read(key))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def read_documents_by_key(
    store: Any, keys: Iterable[str], max_workers: int = 32
) -> list[dict[str, Any] | None]:
    """Read documents in parallel; result aligned with ``keys`` (None = unreadable)."""
    keys = list(keys)
    if not keys:
        return []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as pool:
        return list(pool.map(lambda key: _read_document(store, key), keys))


def read_documents(
    store: Any, keys: Iterable[str], max_workers: int = 32
) -> list[dict[str, Any]]:
    return [
        document
        for document in read_documents_by_key(store, keys, max_workers)
        if document is not None
    ]


def flatten_records(documents: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (event, model), newest scoring first."""
    rows: list[dict[str, Any]] = []
    for document in documents:
        for record in document.get("predictions", []) or []:
            if not isinstance(record, dict):
                continue
            rows.append(
                {
                    "event_id": document.get("event_id"),
                    "event_timestamp": document.get("event_timestamp"),
                    "scored_at": document.get("scored_at"),
                    "source": document.get("source", SIMULATED_SOURCE),
                    **record,
                }
            )
    rows.sort(
        key=lambda row: (str(row.get("scored_at") or ""), str(row.get("event_timestamp") or "")),
        reverse=True,
    )
    return rows
