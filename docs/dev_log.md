# Development log

## 2026-11-18 - Kafka producer (`feat/kafka-producer`)

### Steps

1. Read `docs/event_schema.md` and the `application_train.csv` header to confirm
   the `schema-v1` metadata fields and feature fields.
2. Created `C:\Users\SINORFI\Desktop\CreditRisk\src\ingestion\kafka_producer.py`:
   builds `schema-v1` events from CSV rows, sends JSON to Kafka with
   `SK_ID_CURR` as the key, supports bad-event injection, and prints a summary.
3. Created `C:\Users\SINORFI\Desktop\CreditRisk\tests\unit\test_kafka_producer.py`:
   nine offline tests for event building, `NaN` to `null`, timestamps, bad
   events, delivery counting, and a mocked producer.
4. Created `C:\Users\SINORFI\Desktop\CreditRisk\docs\kafka_producer.md`: purpose,
   flow, event examples, PowerShell commands, `rpk` check, design choices,
   tests, and limits.
5. Updated `C:\Users\SINORFI\Desktop\CreditRisk\pyproject.toml`: declared the
   runtime dependencies, including `confluent-kafka>=2.0.0`.
6. Updated `C:\Users\SINORFI\Desktop\CreditRisk\README.md`: added the one-line
   link to `docs/kafka_producer.md`.
7. Created `C:\Users\SINORFI\Desktop\CreditRisk\docs\dev_log.md`: this entry.

### Commands and results

- `.\.venv\Scripts\python.exe -m pytest tests\unit\test_kafka_producer.py -q`
  -> `9 passed in 0.55s`.
- `.\.venv\Scripts\python.exe -m ruff check src\ingestion\kafka_producer.py tests\unit\test_kafka_producer.py`
  -> `All checks passed!`.
- Offline sanity check with `read_applications('data/raw/application_train.csv', 1)`
  and `build_event(...)` -> `TARGET` absent, valid JSON, integer `SK_ID_CURR`,
  timestamp `2026-11-11T10:15:30Z`.

### Not done

- Did not run the producer or `rpk` against Redpanda, because the task said to
  run only the unit tests.
- Did not add `confluent-kafka` to `requirements.txt`, because the file rules
  allowed only `pyproject.toml` for a missing dependency. It is declared in
  `pyproject.toml` and is already installed in `.venv`.
- Did not implement the consumer, dead-letter queue routing, or S3 writing; those
  are outside this task.

## 2026-11-18 - Kafka consumer, validator, and storage (`feat/kafka-consumer`)

### Steps

1. Read `docs/event_schema.md` and the existing producer to reuse the
   `schema-v1` field names and rules.
2. Filled `C:\Users\SINORFI\Desktop\CreditRisk\src\ingestion\event_validator.py`:
   validates raw JSON bytes against `schema-v1` and returns `valid`, `event`, and
   `errors` without crashing on bad input.
3. Filled `C:\Users\SINORFI\Desktop\CreditRisk\src\storage\local_storage.py`:
   saves valid and rejected events under `local_lake/raw` and
   `local_lake/rejected` with deterministic keys.
4. Filled `C:\Users\SINORFI\Desktop\CreditRisk\src\storage\s3_storage.py`:
   writes the same keys to S3 using the bucket from `CREDIT_RISK_BUCKET` and the
   `us-east-1` region.
5. Filled `C:\Users\SINORFI\Desktop\CreditRisk\src\ingestion\kafka_consumer.py`:
   reads messages, validates them, stores valid events, sends invalid events to
   storage and the DLQ, commits after storage, and prints a summary.
6. Filled `C:\Users\SINORFI\Desktop\CreditRisk\tests\unit\test_storage.py` and
   created `C:\Users\SINORFI\Desktop\CreditRisk\tests\unit\test_event_validator.py`
   and `C:\Users\SINORFI\Desktop\CreditRisk\tests\unit\test_kafka_consumer.py`:
   offline tests with fake storage, S3 client, Kafka consumer, and producer.
7. Created `C:\Users\SINORFI\Desktop\CreditRisk\docs\kafka_consumer.md`: purpose,
   flow, validation table, storage layout, PowerShell commands, checks, design
   choices, tests, and limits.
8. Updated `C:\Users\SINORFI\Desktop\CreditRisk\pyproject.toml`: added
   `boto3>=1.28.0`.
9. Updated `C:\Users\SINORFI\Desktop\CreditRisk\README.md`: added the one-line
   link to `docs/kafka_consumer.md` next to the producer link.
10. Updated `C:\Users\SINORFI\Desktop\CreditRisk\docs\dev_log.md`: this entry.

### Commands and results

- `.\.venv\Scripts\python.exe -m pytest tests\unit\test_event_validator.py tests\unit\test_storage.py tests\unit\test_kafka_consumer.py -q`
  -> `33 passed in 0.30s`.
- `.\.venv\Scripts\python.exe -m ruff check src\ingestion\event_validator.py src\ingestion\kafka_consumer.py src\storage\local_storage.py src\storage\s3_storage.py tests\unit\test_event_validator.py tests\unit\test_storage.py tests\unit\test_kafka_consumer.py`
  -> `All checks passed!`.

### Not done

- Did not run the consumer against Redpanda or AWS, because the task said not to.
- Did not install or call boto3; the S3 tests use a fake client.
- Did not add `boto3` to `requirements.txt`, because the file rules allowed only
  `pyproject.toml` for a missing dependency.
- Did not implement Lambda, CloudWatch, retries, or DLQ replay; those are outside
  this task.

## 2026-11-29 - Pipeline status, CloudWatch visibility, and final proof (`feat/cloudwatch-pipeline-status`)

### Steps

1. Created branch `feat/cloudwatch-pipeline-status` from updated `main` at
   `efac881 Merge pull request #25 from NOURSHILI-debug/feat/lambda-parquet`.
2. Read the Lambda, consumer, API, dashboard, storage, and test conventions
   before changing code.
3. Checked the live S3 bucket `credit-risk-498265543404`, Lambda
   `credit-risk-lambda-parquet`, trigger `lambda-parquet-raw-json`, and policy
   sid `s3-invoke-lambda-parquet`. Costs were stated before AWS actions.
4. Built two new synthetic events from CSV rows 40 and 41 using inline event
   construction because `src/ingestion/kafka_producer.py` has no offset option.
   A candidate check reported `raw_events_checked=40`,
   `distinct_sk_ids=40`, `valid_candidate_present=False`, and
   `invalid_source_candidate_present=False`.
5. Ran the S3 consumer and got `read=2, valid=1, rejected=1, failed=0`. The
   invalid event also appeared on `loan-applications-dlq` at offset `3` with a
   validation error header. No applicant values were copied into logs or docs.
6. The automatic S3→Lambda trigger did not deliver either new object. No new
   log stream, no `Invocations` datapoint, and no processed object appeared;
   re-applying the same notification config and re-PUTting the raw object did
   not help. A `HeadObject` on the expected processed key returned the exact
   error `An error occurred (404) when calling the HeadObject operation: Not Found`.
7. Used manual Lambda invokes only as a fallback proof. The valid invoke
   request id was `ebe767dc-ae88-45f2-920d-2911b89d47d1`; the corrupted invoke
   request id was `f67e7343-2795-441d-a6a7-340c7f104029`. The rejection proof
   used `reason=validation_failed` and the exact JSON parse error; no applicant
   data was repeated.
8. Created metric filter `credit-risk-lambda-parquet-failures` with final
   pattern `{ ($.event = "lambda_parquet") && ($.status = "rejected_invalid" || $.status = "rejected_conflict" || $.status = "failed") }`,
   metric `CreditRiskPipelineFailures` in namespace `CreditRisk/Processing`,
   alarm `credit-risk-pipeline-failures-alarm`, and `7`-day retention on
   `/aws/lambda/credit-risk-lambda-parquet`.
9. Implemented `src/monitoring/pipeline_status.py`,
   `GET /pipeline/status`, the dashboard section, contract tests, and
   `docs/pipeline_status_schema.md`.
10. Created `docs/PHASE2_FINAL_REPORT_PIPELINE_STATUS.md` with the evidence
    table, gate decisions, resource names, costs, and explicit limits.

### Commands and results

- `python -m ruff check src tests` -> `All checks passed!`.
- `python -m pytest -q -p no:cacheprovider` -> `366 passed, 10 skipped in 139.02s (0:02:19)`.
- Targeted pipeline tests -> `17 passed in 35.07s` before the final full run.
- `aws s3api head-object --bucket credit-risk-498265543404 --key processed/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.parquet`
  -> exact `404 Not Found`; automatic trigger was not proven.
- `aws cloudwatch get-metric-statistics --namespace CreditRisk/Processing --metric-name CreditRiskPipelineFailures --statistics Sum`
  -> `Sum=1.0` at `2026-11-29T11:13:00+01:00` and `2026-11-29T11:14:00+01:00`.
- `aws cloudwatch describe-alarms --alarm-names credit-risk-pipeline-failures-alarm`
  -> state `ALARM`.
- Built-in `AWS/Lambda Errors` -> `Sum=0.0` at `2026-11-29T11:11:00+01:00`
  and `2026-11-29T11:12:00+01:00`; rejections are not Lambda errors.

### Costs

- AWS read/list/invoke actions and the two manual invokes: `0 credits`.
- Metric filter, alarm, and log retention change: `0 credits` immediate;
  possible ongoing charge of about `$0.40/month` if billed (1 custom metric
  plus 1 alarm).
- No IAM resources were created.

### Not done

- Did not prove automatic S3→Lambda delivery. The final report marks gate
  `(a)` as not proven and does not claim a permission denial without an exact
  error.
- Did not create IAM resources or use workaround delivery paths.
- Did not commit temporary helpers under
  `C:\Users\SINORFI\AppData\Local\Temp\opencode\` or ignored `aws/lambda/build`
  artifacts.
- One early manual valid invoke was followed by, rather than preceded by, the
  `0 credits` statement; this is disclosed in the final report.
