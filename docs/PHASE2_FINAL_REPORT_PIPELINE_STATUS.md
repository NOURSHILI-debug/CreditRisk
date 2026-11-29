# Phase 2 Final Report — Pipeline Status and CloudWatch Visibility

**Repository:** `CreditRisk`
**Branch:** `feat/cloudwatch-pipeline-status`
**Base commit:** `efac881 Merge pull request #25 from NOURSHILI-debug/feat/lambda-parquet`
**Report date:** 2026-11-29
**Role:** Person 2 — dashboard, API, pipeline observability, AWS evidence

---

## A. Summary

| Area | Result |
|---|---|
| New valid + invalid events | Produced |
| Consumer routing | Proven: `read=2, valid=1, rejected=1, failed=0` |
| Invalid event in DLQ | Proven |
| Lambda rejection to `rejected/` | Proven by manual invoke fallback |
| Automatic S3→Lambda trigger | **Not proven** |
| CloudWatch failure metric + alarm | Proven |
| Pipeline status API + dashboard | Implemented and tested |
| Final `ruff` | `All checks passed!` |
| Final `pytest` | `369 passed, 10 skipped in 89.60s (0:01:29)` |
| Immediate AWS cost | `0 credits` |
| Possible ongoing AWS cost | About `$0.40/month` if billed |

---

## B. Evidence table

| Test | Command | Result | Real numbers / evidence |
|---|---|---|---|
| New-event candidate check | `python C:\Users\SINORFI\AppData\Local\Temp\opencode\check_candidate.py` | PASS | `raw_events_checked=40`, `distinct_sk_ids=40`, `valid_candidate_present=False`, `invalid_source_candidate_present=False` |
| Produce two new synthetic events | `python C:\Users\SINORFI\AppData\Local\Temp\opencode\produce_events.py` | PASS | valid `8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f`; invalid `b3d3e5c9-72b7-5641-9534-47ebd086b23b`; temporary helper not committed |
| S3 consumer routing | `python -m ingestion.kafka_consumer --storage s3 --max-messages 2 --group-id credit-risk-consumer --timeout 10` | PASS | `read=2`, `valid=1`, `rejected=1`, `failed=0` |
| DLQ check | `docker exec redpanda rpk topic consume loan-applications-dlq --offset 3 --num 1` | PASS | invalid event id `b3d3e5c9-72b7-5641-9534-47ebd086b23b`; validation error header; applicant values not reproduced |
| Automatic raw→processed (wildcard trigger) | `aws s3api head-object --bucket credit-risk-498265543404 --key processed/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.parquet` | **FAIL / NOT PROVEN** | Exact error: `An error occurred (404) when calling the HeadObject operation: Not Found`; no new log stream; no `Invocations` datapoint |
| Explicit `ObjectCreated:Put` trigger | `powershell -NoProfile -ExecutionPolicy Bypass -File .\aws\lambda\configure_trigger.ps1` then `aws s3api get-bucket-notification-configuration --bucket credit-risk-498265543404 --region us-east-1 --output json` | PASS config, FAIL delivery | `Events: ["s3:ObjectCreated:Put"]`, prefix `raw/date=`, suffix `.json`; `AddPermission` returned `ResourceConflictException` because sid `s3-invoke-lambda-parquet` already exists, which is harmless |
| New unused candidate | Temp helper `produce_new_event.py` scanning `raw/date=`, `rejected/date=`, `processed/date=` | PASS | `candidate_not_in_s3=true`; event id `d7aba971-83fd-539c-be1f-8d224fc17531`; no applicant values printed |
| New consumer event | `python -m ingestion.kafka_consumer --storage s3 --max-messages 1` | PASS | `read=1, valid=1, rejected=0, failed=0`; raw key `raw/date=2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.json`, `LastModified 2026-11-29T10:53:50+00:00`, `ContentLength=585` |
| Automatic raw→processed (explicit Put) | `aws s3api head-object --bucket credit-risk-498265543404 --key processed/date=2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.parquet` | **FAIL / NOT PROVEN** | Exact error: `An error occurred (404) when calling the HeadObject operation: Not Found` after polling for 60 seconds; no manual invoke was made |
| Invocation and log check for explicit Put attempt | `get_metric_statistics` for `Invocations`/`Errors` and `logs filter-log-events` with the new event id | FAIL | `Invocations []`, `Errors []`, `event_log_count 0` in the 20-minute window ending after the attempted delivery |
| CloudTrail availability | `aws cloudtrail describe-trails --region us-east-1 --output json` and `lookup-events` for `InvokeFunction` | No exact denial found | `trailList: []`; `Events: []`; no Learner Lab permission error was observed |
| Manual valid Lambda invoke | `.\aws\lambda\invoke.ps1 -Key raw/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.json` | PASS, manual only | Request id `ebe767dc-ae88-45f2-920d-2911b89d47d1`; processed object size `6044`, `LastModified 2026-11-29T10:11:40+00:00` |
| Manual corrupted Lambda invoke | `.\aws\lambda\invoke.ps1 -Key raw/date=2026-11-29/3d37f303-3ae5-4455-9aea-469cf9c3ed97.json` | PASS, manual only | Request id `f67e7343-2795-441d-a6a7-340c7f104029`; `reason=validation_failed`; exact JSON parse error recorded |
| Rejected object check | `aws s3api head-object --bucket credit-risk-498265543404 --key rejected/date=2026-11-29/lambda-9970ff7b04154f096bb4c41d31ad39c239230c200e202cb2385f12198ced162a-9970ff7b0415.json` | PASS | `source_key=raw/date=2026-11-29/3d37f303-3ae5-4455-9aea-469cf9c3ed97.json`; no applicant data in report |
| Metric filter/alarm | `aws cloudwatch get-metric-statistics --namespace CreditRisk/Processing --metric-name CreditRiskPipelineFailures --statistics Sum` and `aws cloudwatch describe-alarms --alarm-names credit-risk-pipeline-failures-alarm` | PASS | `Sum=1.0` at `2026-11-29T11:13:00+01:00` and `2026-11-29T11:14:00+01:00`; alarm state `ALARM` |
| Built-in Lambda errors | `aws cloudwatch get-metric-statistics --namespace AWS/Lambda --metric-name Errors --dimensions Name=FunctionName,Value=credit-risk-lambda-parquet --statistics Sum` | PASS, context | `Sum=0.0` at `2026-11-29T11:11:00+01:00` and `2026-11-29T11:12:00+01:00`; rejections are not Lambda errors |
| Log retention | `aws logs describe-log-groups --log-group-name-prefix /aws/lambda/credit-risk-lambda-parquet` | PASS | `retentionInDays=7` |
| Pipeline tests | `python -m pytest -q -p no:cacheprovider tests/unit/test_pipeline_status.py tests/unit/test_pipeline_status_api.py tests/unit/test_dashboard_pipeline_status.py` | PASS | `17 passed in 35.07s` |
| Lint | `python -m ruff check src tests` | PASS | `All checks passed!` |
| Full suite | `python -m pytest -q -p no:cacheprovider` | PASS | `369 passed, 10 skipped in 89.60s (0:01:29)` |

---

## C. Phase 2 gate decisions

| Gate | Decision | Evidence |
|---|---|---|
| `(a)` Automatic raw JSON → processed Parquet | **FAIL / NOT PROVEN** | Raw object existed with a matching config/policy/prefix/suffix; no Lambda invocation, no new log stream, no `Invocations` datapoint, no processed object. Re-applying `lambda-parquet-raw-json` with explicit `s3:ObjectCreated:Put` and producing a second unused event still produced `Invocations []`, `Errors []`, `event_log_count 0`, and `HeadObject` exact `404 Not Found`. Manual invoke fallback succeeded but does not prove automatic delivery. |
| `(b)` Bad event appears in `rejected/` and DLQ | PASS | Consumer summary `rejected=1`; invalid event id `b3d3e5c9-72b7-5641-9534-47ebd086b23b` observed on `loan-applications-dlq` offset `3`; manual corrupted invoke created rejected object with `reason=validation_failed` and JSON parse error. |
| `(c)` Metric filter and alarm show failure | PASS | Filter `credit-risk-lambda-parquet-failures`; metric `CreditRiskPipelineFailures` `Sum=1.0` at two datapoints; alarm `credit-risk-pipeline-failures-alarm` state `ALARM`. |

**Overall gate:** Phase 2 is **not fully closed** because `(a)` is not proven. Do
not report the automatic pipeline as working.

---

## D. AWS resources and names

| Resource | Name / identifier | Action | Created this task? |
|---|---|---|---|
| S3 bucket | `credit-risk-498265543404` | Read and PUT raw/rejected/processed objects | No |
| S3 event notification | `lambda-parquet-raw-json` | Verified; re-applied with explicit `s3:ObjectCreated:Put`; did not trigger | No |
| Bucket policy statement | `s3-invoke-lambda-parquet` | Verified | No |
| Lambda | `credit-risk-lambda-parquet` (`arn:aws:lambda:us-east-1:498265543404:function:credit-risk-lambda-parquet`) | Verified and manually invoked | No |
| IAM role | `arn:aws:iam::498265543404:role/LabRole` | Verified on Lambda | No |
| Lambda layer | `arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python313:17` | Verified | No |
| Log group | `/aws/lambda/credit-risk-lambda-parquet` | Read logs; retention set to `7` days | No |
| Metric filter | `credit-risk-lambda-parquet-failures` | Created and corrected | Yes |
| Metric | `CreditRiskPipelineFailures` in `CreditRisk/Processing` | Created by filter; observed `Sum=1.0` twice | Yes |
| CloudWatch alarm | `credit-risk-pipeline-failures-alarm` | Created; observed `ALARM` | Yes |
| Raw object | `raw/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.json` | PUT for trigger test and manual invoke | Yes |
| Raw object | `raw/date=2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.json` | PUT for explicit `ObjectCreated:Put` trigger test; no processed object followed | Yes |
| Processed object | `processed/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.parquet` | Created by manual invoke only | Yes |
| Rejected object | `rejected/date=2026-11-29/lambda-9970ff7b04154f096bb4c41d31ad39c239230c200e202cb2385f12198ced162a-9970ff7b0415.json` | Created by manual corrupted invoke | Yes |
| Kafka topic | `loan-applications` | Produced two initial events plus trigger-test events; one accidental repeat of `b3d3e5c9-72b7-5641-9534-47ebd086b23b` was skipped via offset seek before S3 write | No |
| Kafka topic | `loan-applications-dlq` | Observed invalid event at offset `3` | No |

No IAM resources were created. No credentials or applicant data were logged or
committed.

---

## E. Costs

| Action | Immediate cost | Ongoing estimate |
|---|---:|---|
| AWS list/read/head calls | `0 credits` | None |
| S3 PUTs for test objects | `0 credits` | Normal storage for three small objects |
| Two manual Lambda invokes | `0 credits` | None |
| Metric filter creation/correction | `0 credits` | Included in metric estimate |
| CloudWatch alarm creation | `0 credits` | About `$0.40/month` if billed (1 custom metric + 1 alarm) |
| Log retention change to `7` days | `0 credits` | No added charge |
| Trigger reconfiguration to explicit `s3:ObjectCreated:Put` | `0 credits` | None |
| Kafka offset seek to skip the accidental repeat | `0 credits` | None |
| Second trigger-test event, consumer run, and 60-second poll | `0 credits` | Normal storage for the small raw object |

**Total immediate stated cost: `0 credits`.**
**Possible ongoing charge: about `$0.40/month` if the Learner Lab bills custom
metrics/alarms.**

Cost was stated before AWS actions except for the first manual valid invoke,
where the `0 credits` statement was given immediately after the command. This
is disclosed rather than presented as fully compliant.

---

## F. Pipeline status implementation

- `src/monitoring/pipeline_status.py` builds the status payload from S3 when
  `CREDIT_RISK_BUCKET` is set, otherwise from `local_lake/`.
- Counted keys are `raw/date=YYYY-MM-DD/*.json`,
  `processed/date=YYYY-MM-DD/*.parquet`, and
  `rejected/date=YYYY-MM-DD/*.json`.
- `error_count` is the number of rejected objects. No count is defaulted to
  zero when the lake cannot be read.
- `GET /pipeline/status` returns 200 when readable and 503 with null counts
  when unavailable. The exact contract is in
  `docs/pipeline_status_schema.md`.
- The Overview page shows raw/processed/rejected/error metrics, the
  `simulated_streaming` label, last event timestamp, and generation time. It
  shows a warning and no substitute numbers when unavailable or in mock mode.
- Existing API and dashboard field names were not renamed.

---

## G. Files changed

| Area | Files |
|---|---|
| Code (`ac389d3`) | `src/monitoring/pipeline_status.py`, `src/api/routers/pipeline.py`, `src/api/main.py`, `src/api/schemas.py`, `src/api/state.py`, `src/dashboard/api_client.py`, `src/dashboard/data_access.py`, `src/dashboard/pages/overview.py` |
| Tests (`8c9fc16`, `cbf2988`) | `tests/unit/test_pipeline_status.py`, `tests/unit/test_pipeline_status_api.py`, `tests/unit/test_dashboard_pipeline_status.py`, `tests/unit/test_dashboard_overview.py`, `tests/integration/test_dashboard_assistant.py` |
| Trigger fix (`827830c`, `77fd19a`) | `aws/lambda/configure_trigger.ps1` |
| Trigger tests (`4061e4f`, `c3d772e`) | `tests/unit/test_configure_trigger_script.py` |
| Docs (this commit) | `docs/pipeline_status_schema.md`, `docs/api_contract.md`, `docs/dev_log.md`, `docs/PHASE2_FINAL_REPORT_PIPELINE_STATUS.md` |

Ignored `aws/lambda/build` artifacts and temporary helpers under
`C:\Users\SINORFI\AppData\Local\Temp\opencode\` were not committed.

---

## H. Not proven / limits

- Automatic S3→Lambda delivery is not proven; no exact AWS denial error was
  observed. `CloudTrail describe-trails` returned `trailList: []` and
  `lookup-events` for `InvokeFunction` returned `Events: []`; do not claim a
  Learner Lab IAM restriction without an exact error.
- Switching the trigger from `s3:ObjectCreated:*` to explicit
  `s3:ObjectCreated:Put` did not change the result, so the silent non-delivery
  is not explained by the event wildcard or by a filter/policy mismatch.
- Manual invokes prove Lambda processing and rejection only, not the automatic
  trigger.
- No new IAM resources were created and no permission workaround was used.
- The custom metric and alarm prove observability of Lambda-emitted rejection
  logs; they do not prove the missing S3 event delivery.
- Applicant identifiers and values from the DLQ output were excluded from
  logs, tests, docs, and this report.
