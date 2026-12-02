from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from monitoring.pipeline_status import (
    RECENT_OBJECTS_TO_READ,
    SOURCE,
    LocalStatusReader,
    S3StatusReader,
    build_status,
    get_pipeline_status,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_local_status_counts_only_pipeline_objects(tmp_path: Path) -> None:
    lake = tmp_path / "local_lake"
    _write(
        lake / "raw/date=2026-11-11/a.json",
        json.dumps({"event_timestamp": "2026-11-11T10:15:30Z"}),
    )
    _write(lake / "raw/application_train.csv", "not,a,pipeline,object")
    _write(lake / "raw/date=2026-11-11/notes.txt", "ignored")
    processed = lake / "processed/date=2026-11-11/a.parquet"
    processed.parent.mkdir(parents=True, exist_ok=True)
    processed.write_bytes(b"not-a-real-parquet")
    _write(
        lake / "rejected/date=2026-11-29/b.json",
        json.dumps(
            {
                "reason": "validation_failed",
                "raw": json.dumps({"event_timestamp": "2026-11-29T09:00:00Z"}),
            }
        ),
    )

    status = build_status(LocalStatusReader(lake))

    assert status["status"] == "available"
    assert status["counts"] == {"raw": 1, "processed": 1, "rejected": 1, "predictions": 0}
    assert status["last_event_timestamp"] == "2026-11-29T09:00:00Z"
    assert status["error_count"] == 1
    assert status["source"] == SOURCE
    assert status["generated_at"]


def test_local_status_uses_parquet_timestamp_when_no_json_events(
    tmp_path: Path,
) -> None:
    lake = tmp_path / "local_lake"
    table = pa.table(
        {"event_timestamp": ["2026-11-28T12:00:00Z"]},
        schema=pa.schema([("event_timestamp", pa.string())]),
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    target = lake / "processed/date=2026-11-28/a.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.getvalue())

    status = build_status(LocalStatusReader(lake))

    assert status["counts"] == {"raw": 0, "processed": 1, "rejected": 0, "predictions": 0}
    assert status["last_event_timestamp"] == "2026-11-28T12:00:00Z"
    assert status["error_count"] == 0


def test_missing_storage_and_empty_storage_are_unavailable(tmp_path: Path) -> None:
    for reader in (
        LocalStatusReader(tmp_path / "missing"),
        LocalStatusReader(tmp_path),
    ):
        status = build_status(reader)
        assert status["status"] == "unavailable"
        assert status["counts"] == {"raw": None, "processed": None, "rejected": None, "predictions": None}
        assert status["error_count"] is None
        assert status["last_event_timestamp"] is None
        assert status["source"] == SOURCE
        assert status["message"]


def test_list_failure_is_unavailable_without_credentials() -> None:
    class FailingReader:
        def list_keys(self) -> list[str]:
            raise RuntimeError("secret-token-should-not-appear")

    status = build_status(FailingReader())
    assert status["status"] == "unavailable"
    assert "RuntimeError" in status["message"]
    assert "secret-token" not in status["message"]


class _FakePaginator:
    def __init__(self, keys: list[str]) -> None:
        self.keys = keys

    def paginate(self, **_: Any) -> list[dict[str, Any]]:
        return [{"Contents": [{"Key": key} for key in self.keys]}]


class _FakeS3Client:
    def __init__(self, keys: list[str], bodies: dict[str, bytes]) -> None:
        self.paginator = _FakePaginator(keys)
        self.bodies = bodies

    def get_paginator(self, _name: str) -> _FakePaginator:
        return self.paginator

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        del Bucket
        return {"Body": io.BytesIO(self.bodies[Key])}


def test_s3_reader_counts_objects_and_ignores_non_pipeline_keys() -> None:
    raw_key = "raw/date=2026-11-11/event.json"
    rejected_key = "rejected/date=2026-11-29/bad.json"
    raw = json.dumps({"event_timestamp": "2026-11-11T10:15:30Z"}).encode("utf-8")
    rejected = json.dumps(
        {"raw": json.dumps({"event_timestamp": "2026-11-29T09:00:00Z"})}
    ).encode("utf-8")
    client = _FakeS3Client(
        [
            "raw/",
            "raw/application_train.csv",
            raw_key,
            "processed/date=2026-11-11/event.txt",
            "rejected/",
            rejected_key,
        ],
        {raw_key: raw, rejected_key: rejected},
    )

    status = build_status(S3StatusReader(bucket="test-bucket", client=client))

    assert status["counts"] == {"raw": 1, "processed": 0, "rejected": 1, "predictions": 0}
    assert status["last_event_timestamp"] == "2026-11-29T09:00:00Z"


class _DatedPaginator:
    def __init__(self, items: list[tuple[str, datetime]]) -> None:
        self.items = items

    def paginate(self, **_: Any) -> list[dict[str, Any]]:
        return [
            {"Contents": [{"Key": key, "LastModified": when} for key, when in self.items]}
        ]


class _CountingS3Client(_FakeS3Client):
    def __init__(self, items: list[tuple[str, datetime]], bodies: dict[str, bytes]) -> None:
        super().__init__([key for key, _ in items], bodies)
        self.paginator = _DatedPaginator(items)
        self.reads: list[str] = []

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.reads.append(Key)
        return super().get_object(Bucket, Key)


def test_s3_status_reads_only_the_newest_objects_but_counts_all() -> None:
    items: list[tuple[str, datetime]] = []
    bodies: dict[str, bytes] = {}
    for index in range(RECENT_OBJECTS_TO_READ + 4):
        key = f"raw/date=2026-11-11/event-{index:02d}.json"
        items.append((key, datetime(2026, 12, 2, 10, index, tzinfo=timezone.utc)))
        bodies[key] = json.dumps(
            {"event_timestamp": f"2026-11-11T10:{index:02d}:00Z"}
        ).encode("utf-8")
    client = _CountingS3Client(items, bodies)

    status = build_status(S3StatusReader(bucket="test-bucket", client=client))

    assert status["counts"]["raw"] == RECENT_OBJECTS_TO_READ + 4
    assert len(client.reads) == RECENT_OBJECTS_TO_READ
    newest = f"2026-11-11T10:{RECENT_OBJECTS_TO_READ + 3:02d}:00Z"
    assert status["last_event_timestamp"] == newest


def test_get_pipeline_status_uses_supplied_reader(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    _write(
        lake / "raw/date=2026-11-11/event.json",
        json.dumps({"event_timestamp": "2026-11-11T10:15:30Z"}),
    )
    status = get_pipeline_status(LocalStatusReader(lake))
    assert status["status"] == "available"
    assert status["counts"]["raw"] == 1
