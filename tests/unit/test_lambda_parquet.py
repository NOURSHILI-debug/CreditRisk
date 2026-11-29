from __future__ import annotations

import io
import json
import uuid

import pyarrow.parquet as pq

from lambda_processing import handler as lp

BUCKET = "credit-risk-123456789012"
DATE = "2026-11-11"
EVENT_ID = "5b0f3d2e-8f3a-4a4e-9d0c-2f6b1a7c9e10"


class NotFound(Exception):
    def __init__(self) -> None:
        self.response = {
            "Error": {"Code": "404", "Message": "Not Found"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        }


class FakeBody:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_calls: list[dict] = []
        self.get_calls: list[str] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        assert Bucket == BUCKET
        if Key not in self.objects:
            raise NotFound()
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict:
        assert Bucket == BUCKET
        self.get_calls.append(Key)
        if Key not in self.objects:
            raise NotFound()
        return {"Body": FakeBody(self.objects[Key])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: object) -> dict:
        assert Bucket == BUCKET
        self.put_calls.append({"Key": Key, "Body": Body, **kwargs})
        self.objects[Key] = Body
        return {}


def _event() -> dict:
    return {
        "event_id": EVENT_ID,
        "event_timestamp": "2026-11-11T10:15:30Z",
        "schema_version": "schema-v1",
        "SK_ID_CURR": 100002,
        "NAME_CONTRACT_TYPE": "Cash loans",
        "NAME_INCOME_TYPE": "Working",
        "NAME_EDUCATION_TYPE": "Secondary / secondary special",
        "NAME_FAMILY_STATUS": "Single / not married",
        "NAME_HOUSING_TYPE": "House / apartment",
        "AMT_INCOME_TOTAL": 202500.0,
        "AMT_CREDIT": 406597.5,
        "AMT_ANNUITY": 24700.5,
        "AMT_GOODS_PRICE": 351000.0,
        "DAYS_BIRTH": -9461,
        "DAYS_EMPLOYED": -637,
        "CNT_CHILDREN": 0,
        "CNT_FAM_MEMBERS": 1.0,
    }


def _record(key: str, event_name: str = "ObjectCreated:Put") -> dict:
    return {
        "eventSource": "aws:s3",
        "eventName": event_name,
        "s3": {
            "bucket": {"name": BUCKET},
            "object": {"key": key},
        },
    }


def _run(s3: FakeS3, records: list[dict]) -> dict[str, int]:
    return lp.lambda_handler(
        {"Records": records},
        None,
        s3_client=s3,
    )


def test_valid_event_writes_explicit_schema_and_hash_metadata(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    event = _event()
    for field in lp.PARQUET_SCHEMA.names[4:]:
        event[field] = None
    source_key = f"raw/date={DATE}/{EVENT_ID}.json"
    s3 = FakeS3()
    s3.objects[source_key] = json.dumps(event).encode("utf-8")

    counts = _run(s3, [_record(source_key)])

    output_key = f"processed/date={DATE}/{EVENT_ID}.parquet"
    assert counts["processed"] == 1
    assert output_key in s3.objects
    schema = pq.read_schema(io.BytesIO(s3.objects[output_key]))
    assert schema.remove_metadata() == lp.PARQUET_SCHEMA.remove_metadata()
    assert "TARGET" not in schema.names
    assert schema.metadata is not None
    assert schema.metadata[lp.HASH_METADATA_KEY].decode("utf-8") == lp.payload_sha256(
        event
    )
    table = pq.read_table(io.BytesIO(s3.objects[output_key]))
    assert table.num_rows == 1
    assert table.column("event_id")[0].as_py() == EVENT_ID
    assert table.column("AMT_CREDIT").type == lp.PARQUET_SCHEMA.field("AMT_CREDIT").type
    assert table.column("NAME_INCOME_TYPE")[0].as_py() is None


def test_rerun_does_not_write_new_object(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    source_key = f"raw/date={DATE}/{EVENT_ID}.json"
    s3 = FakeS3()
    s3.objects[source_key] = json.dumps(_event()).encode("utf-8")

    first = _run(s3, [_record(source_key)])
    output_key = f"processed/date={DATE}/{EVENT_ID}.parquet"
    s3.put_calls.clear()

    second = _run(s3, [_record(source_key)])

    assert first["processed"] == 1
    assert second["skipped_existing"] == 1
    assert second["processed"] == 0
    assert s3.put_calls == []
    assert output_key in s3.objects


def test_corrupted_json_is_rejected_with_lambda_name_and_reason(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    source_key = f"raw/date={DATE}/bad.json"
    s3 = FakeS3()
    s3.objects[source_key] = b"not-json"

    counts = _run(s3, [_record(source_key)])

    assert counts["rejected_invalid"] == 1
    assert not any(key.startswith("processed/") for key in s3.objects)
    rejected_keys = [key for key in s3.objects if key.startswith("rejected/")]
    assert len(rejected_keys) == 1
    assert rejected_keys[0].startswith(f"rejected/date={DATE}/lambda-")
    payload = json.loads(s3.objects[rejected_keys[0]])
    assert payload["reason"] == "validation_failed"
    assert payload["source_key"] == source_key
    assert any("invalid JSON" in error for error in payload["errors"])


def test_same_event_id_different_payload_is_conflict(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    source_key = f"raw/date={DATE}/{EVENT_ID}.json"
    original = _event()
    s3 = FakeS3()
    s3.objects[source_key] = json.dumps(original).encode("utf-8")

    first = _run(s3, [_record(source_key)])
    output_key = f"processed/date={DATE}/{EVENT_ID}.parquet"
    original_object = s3.objects[output_key]
    changed = _event()
    changed["AMT_CREDIT"] = 500000.0
    s3.objects[source_key] = json.dumps(changed).encode("utf-8")

    second = _run(s3, [_record(source_key)])

    assert first["processed"] == 1
    assert second["rejected_conflict"] == 1
    assert s3.objects[output_key] == original_object
    rejected_keys = [key for key in s3.objects if key.startswith("rejected/")]
    assert len(rejected_keys) == 1
    payload = json.loads(s3.objects[rejected_keys[0]])
    assert payload["reason"] == "duplicate_conflict"
    assert payload["payload_sha256"] == lp.payload_sha256(changed)
    assert (
        payload["existing_payload_sha256"]
        == lp.payload_sha256(original)
    )


def test_empty_and_non_s3_events_are_ignored(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    s3 = FakeS3()

    counts = lp.lambda_handler({}, None, s3_client=s3)
    counts = {
        key: counts[key] + lp.lambda_handler(
            {"Records": [{"eventSource": "aws:kinesis"}]},
            None,
            s3_client=s3,
        )[key]
        for key in counts
    }

    assert counts["ignored"] == 1
    assert s3.get_calls == []
    assert s3.put_calls == []


def test_outside_raw_date_and_non_json_keys_are_ignored(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    s3 = FakeS3()
    keys = [
        f"raw/{uuid.uuid4()}.json",
        "raw/application_train.csv",
        f"processed/date={DATE}/{EVENT_ID}.json",
        f"raw/date={DATE}/nested/{EVENT_ID}.json",
    ]

    counts = _run(s3, [_record(key) for key in keys])

    assert counts["ignored"] == len(keys)
    assert s3.get_calls == []
    assert s3.put_calls == []


def test_percent_encoded_equal_sign_in_key_is_decoded(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    decoded_key = f"raw/date={DATE}/{EVENT_ID}.json"
    encoded_key = decoded_key.replace("=", "%3D")
    s3 = FakeS3()
    s3.objects[decoded_key] = json.dumps(_event()).encode("utf-8")

    counts = _run(s3, [_record(encoded_key)])

    output_key = f"processed/date={DATE}/{EVENT_ID}.parquet"
    assert counts["processed"] == 1
    assert s3.get_calls == [decoded_key]
    assert output_key in s3.objects


def test_plus_encoded_filename_character_is_decoded(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUCKET", BUCKET)
    decoded_key = f"raw/date={DATE}/candidate+one.json"
    encoded_key = decoded_key.replace("=", "%3D").replace("+", "%2B")
    s3 = FakeS3()
    s3.objects[decoded_key] = json.dumps(_event()).encode("utf-8")

    counts = _run(s3, [_record(encoded_key)])

    output_key = f"processed/date={DATE}/{EVENT_ID}.parquet"
    assert counts["processed"] == 1
    assert s3.get_calls == [decoded_key]
    assert output_key in s3.objects
