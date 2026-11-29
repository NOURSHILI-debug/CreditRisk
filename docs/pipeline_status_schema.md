# Pipeline status schema

## Purpose

`GET /pipeline/status` reports counts from the simulated streaming lake. It is
an operational view, not a credit decision, and it never contains applicant
records or applicant identifiers.

The label is always `simulated_streaming`. The endpoint does not imply that a
Kafka, S3, or Lambda delivery is healthy; it only counts objects that exist in
the configured lake.

## Source selection

| Condition | Reader |
|---|---|
| `CREDIT_RISK_BUCKET` is set | S3 bucket named by that variable |
| `CREDIT_RISK_BUCKET` is not set | `local_lake/` under the repository root |

S3 listing uses the `ListObjectsV2` paginator. The reader does not read
credentials from source code or logs. If the bucket, prefix, or local directory
cannot be read, the endpoint returns `status="unavailable"` with null counts.

## Counted keys

| Count | Key pattern |
|---|---|
| `raw` | `raw/date=YYYY-MM-DD/<name>.json` |
| `processed` | `processed/date=YYYY-MM-DD/<name>.parquet` |
| `rejected` | `rejected/date=YYYY-MM-DD/<name>.json` |

Directory markers, CSV files such as `raw/application_train.csv`, and files
with other extensions are ignored. Counts are non-negative integers. No value
is defaulted to zero when a count cannot be read.

## Response

```json
{
  "status": "available",
  "counts": {
    "raw": 40,
    "processed": 2,
    "rejected": 1
  },
  "last_event_timestamp": "2026-11-29T09:00:00Z",
  "error_count": 1,
  "source": "simulated_streaming",
  "generated_at": "2026-11-29T09:05:00+00:00",
  "message": "Pipeline counts come from the simulated streaming lake."
}
```

The numeric values above are an illustrative shape, not a live measurement.

| Field | Type | Meaning |
|---|---|---|
| `status` | `"available"` or `"unavailable"` | Whether the lake was readable. |
| `counts.raw` | integer or `null` | Number of matching raw JSON objects. |
| `counts.processed` | integer or `null` | Number of matching processed Parquet objects. |
| `counts.rejected` | integer or `null` | Number of matching rejected JSON objects. |
| `last_event_timestamp` | string or `null` | Latest `event_timestamp` found in raw/rejected JSON, then processed Parquet, then key date. |
| `error_count` | integer or `null` | Number of rejected objects in the lake. |
| `source` | string | Always `simulated_streaming`. |
| `generated_at` | string | UTC timestamp when the response was built. |
| `message` | string | Human-readable explanation. |

## Unavailable response

```json
{
  "status": "unavailable",
  "counts": {
    "raw": null,
    "processed": null,
    "rejected": null
  },
  "last_event_timestamp": null,
  "error_count": null,
  "source": "simulated_streaming",
  "generated_at": "2026-11-29T09:05:00+00:00",
  "message": "Pipeline status is unavailable; no counts were read."
}
```

Unavailable returns HTTP `503` with the same seven top-level keys. The message
may name the exception class but never includes credentials or applicant data.
The dashboard renders a warning and no substitute numbers.

## Dashboard behavior

- Real API mode: calls `GET /pipeline/status` and renders raw, processed,
  rejected, and error counts plus the `simulated_streaming` label.
- Unavailable or malformed response: renders an explicit warning with no
  pipeline metrics.
- Mock mode: returns an explicitly unavailable snapshot; it never invents
  pipeline numbers.

## Tests

- `tests/unit/test_pipeline_status.py` covers local and S3 key filtering,
  Parquet timestamps, unavailable states, and sanitized error messages.
- `tests/unit/test_pipeline_status_api.py` covers the HTTP contract and OpenAPI
  registration.
- `tests/unit/test_dashboard_pipeline_status.py` covers APIClient routing,
  response normalization, 503 payloads, mock mode, and dashboard rendering.
