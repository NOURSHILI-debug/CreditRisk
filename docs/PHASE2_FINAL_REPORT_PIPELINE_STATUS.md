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
| Automatic S3→Lambda trigger | **Proven** with prefix `raw/` and suffix `.json` |
| CloudWatch failure metric + alarm | Proven |
| Pipeline status API + dashboard | Implemented and tested |
| Final `ruff` | `All checks passed!` |
| Final `pytest` | `371 passed, 10 skipped in 96.68s (0:01:36)` |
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
| H1 handler decode inspection | Read `src/lambda_processing/handler.py:12` and `src/lambda_processing/handler.py:187` | PASS | `unquote_plus` is imported and applied to `s3.object.key` before `DATE_KEY_PATTERN` and before `get_object`; no code fix was needed |
| H1 encoded-key unit tests | `python -m pytest -q -p no:cacheprovider tests/unit/test_lambda_parquet.py` | PASS | `8 passed`; new tests cover `raw/date%3D...` and `%2B` filename decoding |
| H1 manual encoded-key handler check | `aws lambda invoke --function-name credit-risk-lambda-parquet --payload file://.../encoded-key-event.json ...` | PASS, handler check only | `StatusCode=200`; response `{"processed": 1, ...}`; request `69883058-a680-493e-9e6e-845207ebaa98`; processed object `d7aba971-83fd-539c-be1f-8d224fc17531.parquet`, `ContentLength=6014`; no gate claim |
| H1 live check after handler verification | New event `06a1889e-e590-5cfc-af88-8cc48217b8ec`, S3 consumer, 180-second wait, no manual invoke | FAIL | Raw `ContentLength=581` at `2026-11-29T11:45:20+00:00`; processed `404 Not Found`; `Invocations total=0`; `Errors total=0`; no log lines |
| H2 prefix `raw/` config | `powershell -NoProfile -ExecutionPolicy Bypass -File .\aws\lambda\configure_trigger.ps1` then `aws s3api get-bucket-notification-configuration ...` | PASS | `Events: ["s3:ObjectCreated:Put"]`, `Prefix: "raw/"`, `Suffix: ".json"`; other notification settings preserved by replacing only id `lambda-parquet-raw-json` |
| H2 live proof | New event `e5fdbba2-b285-5512-9ca2-f6fde601956b`, S3 consumer, 180-second wait, no manual invoke | **PASS** | Raw `ContentLength=583`; processed `ContentLength=6014` at `2026-11-29T11:50:19+00:00`; `Invocations total=1`; `Errors total=0`; request `690eb6c2-28c7-4ef6-bd9e-e316606cbc99` with `status=processed` and summary logs |
| H3 Lambda policy | `aws lambda get-policy --function-name credit-risk-lambda-parquet --region us-east-1 --output json` | PASS | Principal `{"Service":"s3.amazonaws.com"}`; action `lambda:InvokeFunction`; resource `arn:aws:lambda:us-east-1:498265543404:function:credit-risk-lambda-parquet`; `AWS:SourceAccount=498265543404`; `AWS:SourceArn=arn:aws:s3:::credit-risk-498265543404` |
| Manual valid Lambda invoke | `.\aws\lambda\invoke.ps1 -Key raw/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.json` | PASS, manual only | Request id `ebe767dc-ae88-45f2-920d-2911b89d47d1`; processed object size `6044`, `LastModified 2026-11-29T10:11:40+00:00` |
| Manual corrupted Lambda invoke | `.\aws\lambda\invoke.ps1 -Key raw/date=2026-11-29/3d37f303-3ae5-4455-9aea-469cf9c3ed97.json` | PASS, manual only | Request id `f67e7343-2795-441d-a6a7-340c7f104029`; `reason=validation_failed`; exact JSON parse error recorded |
| Rejected object check | `aws s3api head-object --bucket credit-risk-498265543404 --key rejected/date=2026-11-29/lambda-9970ff7b04154f096bb4c41d31ad39c239230c200e202cb2385f12198ced162a-9970ff7b0415.json` | PASS | `source_key=raw/date=2026-11-29/3d37f303-3ae5-4455-9aea-469cf9c3ed97.json`; no applicant data in report |
| Metric filter/alarm | `aws cloudwatch get-metric-statistics --namespace CreditRisk/Processing --metric-name CreditRiskPipelineFailures --statistics Sum` and `aws cloudwatch describe-alarms --alarm-names credit-risk-pipeline-failures-alarm` | PASS | `Sum=1.0` at `2026-11-29T11:13:00+01:00` and `2026-11-29T11:14:00+01:00`; alarm state `ALARM` |
| Built-in Lambda errors | `aws cloudwatch get-metric-statistics --namespace AWS/Lambda --metric-name Errors --dimensions Name=FunctionName,Value=credit-risk-lambda-parquet --statistics Sum` | PASS, context | `Sum=0.0` at `2026-11-29T11:11:00+01:00` and `2026-11-29T11:12:00+01:00`; rejections are not Lambda errors |
| Log retention | `aws logs describe-log-groups --log-group-name-prefix /aws/lambda/credit-risk-lambda-parquet` | PASS | `retentionInDays=7` |
| Pipeline tests | `python -m pytest -q -p no:cacheprovider tests/unit/test_pipeline_status.py tests/unit/test_pipeline_status_api.py tests/unit/test_dashboard_pipeline_status.py` | PASS | `17 passed in 35.07s` |
| Lint | `python -m ruff check src tests` | PASS | `All checks passed!` |
| Full suite | `python -m pytest -q -p no:cacheprovider` | PASS | `371 passed, 10 skipped in 96.68s (0:01:36)` |

---

## C. Phase 2 gate decisions

| Gate | Decision | Evidence |
|---|---|---|
| `(a)` Automatic raw JSON → processed Parquet | **PASS** | With `s3:ObjectCreated:Put`, prefix `raw/`, suffix `.json`, one new unused event produced `read=1, valid=1`, no manual invoke, processed object `6014` bytes, automatic log request `690eb6c2-28c7-4ef6-bd9e-e316606cbc99`, `Invocations total=1`, `Errors total=0`. Earlier explicit `Put` with prefix `raw/date=` produced `Invocations total=0` and processed `404`; changing only the prefix isolated the filter as the cause. |
| `(b)` Bad event appears in `rejected/` and DLQ | PASS | Consumer summary `rejected=1`; invalid event id `b3d3e5c9-72b7-5641-9534-47ebd086b23b` observed on `loan-applications-dlq` offset `3`; manual corrupted invoke created rejected object with `reason=validation_failed` and JSON parse error. |
| `(c)` Metric filter and alarm show failure | PASS | Filter `credit-risk-lambda-parquet-failures`; metric `CreditRiskPipelineFailures` `Sum=1.0` at two datapoints; alarm `credit-risk-pipeline-failures-alarm` state `ALARM`. |

**Overall gate:** Phase 2 is **closed**: `(a)`, `(b)`, and `(c)` are PASS. The
automatic pipeline is proven only with the `raw/` notification prefix; the
`raw/date=` prefix must not be reused for this trigger.

### Root cause

The trigger filter prefix `raw/date=` did not produce S3 notifications in this
environment. Evidence: same bucket, function, policy, event name
`s3:ObjectCreated:Put`, suffix `.json`, and a valid raw object; prefix
`raw/date=` produced `Invocations total=0` and processed `404 Not Found`, while
changing only the prefix to `raw/` produced `Invocations total=1`, automatic
logs, and the processed Parquet object. H1 showed the handler was already
correct, so URL-decoding was not the cause. H3 showed the permission statement
was already correct, so the policy was not the cause.

What is still unsure: the exact service-level reason S3 did not match the
`=` prefix. No CloudTrail trail or invocation error exists in this Lab account,
so the root cause is proven at the configuration level by the controlled prefix
change, not by an AWS error message.

---

## D. AWS resources and names

| Resource | Name / identifier | Action | Created this task? |
|---|---|---|---|
| S3 bucket | `credit-risk-498265543404` | Read and PUT raw/rejected/processed objects | No |
| S3 event notification | `lambda-parquet-raw-json` | Final: explicit `s3:ObjectCreated:Put`, prefix `raw/`, suffix `.json`; proven to trigger automatically | No |
| Bucket policy statement | `s3-invoke-lambda-parquet` | Verified | No |
| Lambda | `credit-risk-lambda-parquet` (`arn:aws:lambda:us-east-1:498265543404:function:credit-risk-lambda-parquet`) | Verified and manually invoked | No |
| IAM role | `arn:aws:iam::498265543404:role/LabRole` | Verified on Lambda | No |
| Lambda layer | `arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python313:17` | Verified | No |
| Log group | `/aws/lambda/credit-risk-lambda-parquet` | Read logs; retention set to `7` days | No |
| Metric filter | `credit-risk-lambda-parquet-failures` | Created and corrected | Yes |
| Metric | `CreditRiskPipelineFailures` in `CreditRisk/Processing` | Created by filter; observed `Sum=1.0` twice | Yes |
| CloudWatch alarm | `credit-risk-pipeline-failures-alarm` | Created; observed `ALARM` | Yes |
| Raw object | `raw/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.json` | PUT for trigger test and manual invoke | Yes |
| Raw object | `raw/date=2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.json` | PUT for explicit `ObjectCreated:Put` trigger test; processed later by H1 manual encoded-key handler check only | Yes |
| Raw object | `raw/date=2026-11-11/06a1889e-e590-5cfc-af88-8cc48217b8ec.json` | PUT for H1 live check; no processed object followed | Yes |
| Raw object | `raw/date=2026-11-11/e5fdbba2-b285-5512-9ca2-f6fde601956b.json` | PUT for H2 live proof; automatic Lambda delivery followed | Yes |
| Processed object | `processed/date=2026-11-11/8ff5fd6c-e9dd-5fed-a9bc-f52e6da8a51f.parquet` | Created by manual invoke only | Yes |
| Processed object | `processed/date=2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.parquet` | Created by H1 manual encoded-key handler check only | Yes |
| Processed object | `processed/date=2026-11-11/e5fdbba2-b285-5512-9ca2-f6fde601956b.parquet` | Created by automatic H2 live proof | Yes |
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
| Three manual Lambda invokes (two earlier fallback proofs, one H1 handler check) | `0 credits` | None |
| Metric filter creation/correction | `0 credits` | Included in metric estimate |
| CloudWatch alarm creation | `0 credits` | About `$0.40/month` if billed (1 custom metric + 1 alarm) |
| Log retention change to `7` days | `0 credits` | No added charge |
| Trigger reconfiguration to explicit `s3:ObjectCreated:Put` | `0 credits` | None |
| Kafka offset seek to skip the accidental repeat | `0 credits` | None |
| Second trigger-test event, consumer run, and 60-second poll | `0 credits` | Normal storage for the small raw object |
| H1 encoded-key manual Lambda handler check and processed object | `0 credits` | Normal storage for one small processed object |
| H1 and H2 live events, consumer runs, and 180-second waits | `0 credits` | Normal storage for small raw/processed objects |
| H2 prefix reconfiguration and H3 policy read | `0 credits` | None |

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
| Trigger fix (`827830c`, `77fd19a`, `8eaf9e9`) | `aws/lambda/configure_trigger.ps1` |
| Trigger tests (`4061e4f`, `c3d772e`, `d045280`) | `tests/unit/test_configure_trigger_script.py` |
| Handler tests (`7549199`) | `tests/unit/test_lambda_parquet.py` |
| Docs (this commit) | `docs/pipeline_status_schema.md`, `docs/api_contract.md`, `docs/dev_log.md`, `docs/lambda_processing.md`, `docs/PHASE2_FINAL_REPORT_PIPELINE_STATUS.md` |

Ignored `aws/lambda/build` artifacts and temporary helpers under
`C:\Users\SINORFI\AppData\Local\Temp\opencode\` were not committed.

---

## H. Not proven / limits

- The exact AWS service-level reason the `raw/date=` notification prefix did
  not match is not proven. No `InvokeFunction` error or CloudTrail trail was
  available; the configuration-level cause is proven by the controlled change
  to `raw/`.
- The percent-encoded prefix `raw/date%3D` and the no-prefix variant were not
  tested because H2 with prefix `raw/` passed.
- The H1 manual invoke proves only that the deployed handler accepts encoded
  S3 keys; it is not used as gate proof.
- No IAM resources were created, and no permission workaround was used. H3
  confirmed the existing permission statement was already correct.
- The custom metric and alarm prove observability of Lambda-emitted rejection
  logs; the automatic gate proof comes from the H2 invocation, log, and
  processed-object evidence instead.
- Applicant identifiers and values from the DLQ output were excluded from
  logs, tests, docs, and this report.
