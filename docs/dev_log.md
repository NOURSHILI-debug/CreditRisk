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

## 2026-11-29 - Gate (a) trigger recheck (`feat/cloudwatch-pipeline-status`)

### Steps

1. Re-read the final report and confirmed gate `(a)` was still
   `FAIL / NOT PROVEN`. Stayed on `feat/cloudwatch-pipeline-status`; did not
   merge or touch `main`.
2. Collected read-only evidence: notification config, Lambda policy, function
   config, raw key listing, CloudWatch `Invocations`/`Errors`, filtered logs,
   and bucket policy. The config, policy, function, prefix, suffix, and key all
   matched; no exact denial error appeared.
3. Changed `aws\lambda\configure_trigger.ps1` to preserve other notification
   configs, replace only `lambda-parquet-raw-json`, and use explicit
   `s3:ObjectCreated:Put` instead of the wildcard. Committed the code as
   `827830c` and `77fd19a`; added static tests as `4061e4f` and `c3d772e`.
4. Re-applied the trigger. `AddPermission` returned
   `ResourceConflictException` for existing sid `s3-invoke-lambda-parquet`,
   which is harmless; `get-bucket-notification-configuration` confirmed
   `Events: ["s3:ObjectCreated:Put"]`.
5. Generated a new event from an unused candidate. The first attempt
   accidentally reused `b3d3e5c9-72b7-5641-9534-47ebd086b23b`; it was skipped
   with `rpk group seek credit-risk-consumer --to end --topics loan-applications`
   (`PRIOR-OFFSET 65`, `CURRENT-OFFSET 66`) before any S3 write. The temp helper
   was then widened to scan `raw/date=`, `rejected/date=`, and
   `processed/date=`, and produced event id
   `d7aba971-83fd-539c-be1f-8d224fc17531`.
6. Ran the S3 consumer with `--max-messages 1` and made no manual Lambda
   invoke. The raw object was written, but no processed object appeared after
   60 seconds.
7. Checked CloudWatch and logs for the new event: `Invocations []`, `Errors []`,
   `event_log_count 0`. Checked CloudTrail: `trailList: []` and no
   `InvokeFunction` events, so no exact Learner Lab denial error was found.
8. Reran ruff and the full pytest suite. Updated the final report with the new
   evidence; gate `(a)` remains `FAIL / NOT PROVEN`.

### Commands and results

- `powershell -NoProfile -ExecutionPolicy Bypass -File .\aws\lambda\configure_trigger.ps1`
  -> explicit `ObjectCreated:Put` config; harmless `ResourceConflictException`
  for the existing policy sid.
- `rpk group seek credit-risk-consumer --to end --topics loan-applications`
  -> `PRIOR-OFFSET 65`, `CURRENT-OFFSET 66`.
- Temp `produce_new_event.py` -> `delivered_to_kafka=true`,
  `candidate_not_in_s3=true`, event id
  `d7aba971-83fd-539c-be1f-8d224fc17531`; no applicant values printed.
- `python -m ingestion.kafka_consumer --storage s3 --max-messages 1` ->
  `read=1, valid=1, rejected=0, failed=0`.
- Head on raw key -> `LastModified 2026-11-29T10:53:50+00:00`,
  `ContentLength=585`.
- Head on processed key -> exact `404 Not Found` after 60 seconds.
- `get_metric_statistics` / `filter-log-events` -> `Invocations []`,
  `Errors []`, `event_log_count 0`.
- `aws cloudtrail describe-trails` -> `trailList: []`; `lookup-events` ->
  `Events: []`.
- `python -m ruff check src tests` -> `All checks passed!`.
- `python -m pytest -q -p no:cacheprovider` -> `369 passed, 10 skipped in 89.60s (0:01:29)`.

### Costs

- Trigger reconfiguration, Kafka offset seek, new event, consumer run, polling,
  CloudWatch/log/CloudTrail reads, and the zero Lambda invocations: `0 credits`.
- Immediate total for this recheck: `0 credits`. No ongoing charge was added
  beyond the previously disclosed metric/alarm estimate.

### Not done

- Did not prove automatic S3→Lambda delivery. Gate `(a)` remains
  `FAIL / NOT PROVEN`.
- Did not claim a Learner Lab IAM denial because no exact denial error was
  observed.
- Did not use a manual invoke for the second trigger test.
- Did not merge or touch `main`.

## 2026-11-29 - H1–H4 hypothesis tests and gate (a) proof (`feat/cloudwatch-pipeline-status`)

### Steps

1. Stayed on `feat/cloudwatch-pipeline-status`; did not merge or touch `main`.
2. H1: inspected `src/lambda_processing/handler.py` and found `unquote_plus`
   already applied to `s3.object.key` before the regex match and S3 GET.
   Added encoded-key unit tests as commit `7549199`.
3. Verified one manual encoded-key invoke with synthetic key
   `raw/date%3D2026-11-11/d7aba971-83fd-539c-be1f-8d224fc17531.json`; it returned
   `processed=1` and produced the processed object. This was only a handler check.
4. H1 live check with prefix `raw/date=`: new event
   `06a1889e-e590-5cfc-af88-8cc48217b8ec`, consumer run, no manual invoke,
   180-second wait; no processed object, `Invocations total=0`, `Errors total=0`,
   no log lines.
5. H2: made the trigger prefix configurable in `configure_trigger.ps1`
   (`8eaf9e9`) with static tests (`d045280`) while preserving other notifications.
   Reconfigured prefix to `raw/`, suffix `.json`, event `s3:ObjectCreated:Put`;
   `get-bucket-notification-configuration` confirmed it.
6. H2 live proof: new event `e5fdbba2-b285-5512-9ca2-f6fde601956b`, consumer run,
   no manual invoke, 180-second wait; processed object existed with
   `ContentLength=6014`, `Invocations total=1`, `Errors total=0`, and automatic
   request `690eb6c2-28c7-4ef6-bd9e-e316606cbc99` emitted `status=processed`.
7. H3: `get-policy` confirmed `s3.amazonaws.com`, `lambda:InvokeFunction`,
   `AWS:SourceAccount=498265543404`, and
   `AWS:SourceArn=arn:aws:s3:::credit-risk-498265543404`.
8. H4: both live checks waited 180 seconds and checked `Invocations`, `Errors`,
   and the log group before concluding.
9. Ran ruff and pytest. Updated `docs/lambda_processing.md`, the final report,
   and this log; gate `(a)` is now PASS.

### Commands and results

- `python -m pytest -q -p no:cacheprovider tests/unit/test_lambda_parquet.py` ->
  `8 passed`.
- `aws lambda invoke ... encoded-key-event.json` -> `StatusCode=200`,
  `{"processed": 1, ...}`, request `69883058-a680-493e-9e6e-845207ebaa98`.
- H1 live: event `06a1889e-e590-5cfc-af88-8cc48217b8ec`; processed `404 Not Found`;
  `Invocations total=0`; `Errors total=0`; no log lines.
- `aws s3api get-bucket-notification-configuration ...` -> `Prefix: "raw/"`,
  `Suffix: ".json"`, `Events: ["s3:ObjectCreated:Put"]`.
- H2 live: event `e5fdbba2-b285-5512-9ca2-f6fde601956b`; processed
  `ContentLength=6014`; `Invocations total=1`; `Errors total=0`; request
  `690eb6c2-28c7-4ef6-bd9e-e316606cbc99`.
- `aws lambda get-policy --function-name credit-risk-lambda-parquet ...` -> all
  expected principal/action/resource/source fields present.
- `python -m ruff check src tests` -> `All checks passed!`.
- `python -m pytest -q -p no:cacheprovider` ->
  `371 passed, 10 skipped in 96.68s (0:01:36)`.

### Costs

- H1 encoded-key manual invoke: `0 credits`.
- H1/H2 live tests, prefix reconfiguration, policy read, and all polling:
  `0 credits`.
- Total immediate cost for this hypothesis pass: `0 credits`. No ongoing charge
  was added beyond the previously disclosed metric/alarm estimate.

### Root cause and uncertainty

- Root cause at configuration level: the notification filter prefix `raw/date=`
  did not deliver events; changing only the prefix to `raw/` produced one
  automatic invocation and the processed object.
- Unsure: the exact AWS service-level reason the `=` prefix did not match. No
  CloudTrail trail or explicit invocation error exists in this Lab account.

## 2026-11-29 - Phase 3 LSTM sequence builder and smoke training (`feat/lstm-model`)

### Steps

1. Started from clean `main`; branch `feat/lstm-model` was absent locally, so it
   was created from `main` with that exact requested name. No changes were made
   on `main`.
2. Re-read `docs/lstm_sequence_design.md`, `src/training/analyze_installments.py`,
   `src/training/train_xgboost.py`, `docs/evaluation.md`,
   `docs/model_contract.md`, `docs/prediction_schema.md`, `pyproject.toml`, and
   all `requirements*.txt` files before changing code.
3. Installed CPU PyTorch from `https://download.pytorch.org/whl/cpu` in the
   project `.venv` and verified `torch==2.15.0+cpu` on Python `3.13.5` with
   `torch.cuda.is_available()=False`.
4. Created `requirements-train.txt` with the installed CPU torch version and
   did not add torch to the API/runtime requirement files.
5. Implemented `src/training/sequence_builder.py`: chunked safe-row streaming,
   six documented features, most-recent-64 heap truncation, left mask, separate
   no-history IDs, train-only scaling with 1st/99th percentile clipping, and a
   JSON scaler artifact.
6. Refactored `src/training/train_xgboost.py` to expose
   `split_application_data()`; XGBoost and LSTM now call the same function.
7. Implemented `src/training/train_lstm.py`: masked one-layer PyTorch LSTM,
   train-only `pos_weight`, PR-AUC early stopping, validation-only F1 threshold,
   XGBoost-style metrics, prediction CSVs, and local metadata artifacts.
8. Added synthetic tests for sequence shape/mask/left padding/recent truncation,
   no-history exclusion, train-only scaling, exact XGBoost split logic, saved
   local split IDs, metrics layout, threshold rule, and model forward/backward
   plus seed determinism.
9. Ran the 5000-applicant, 2-epoch CPU smoke train and wrote local artifacts to
   ignored `models/local_lstm_v1/`.
10. Updated `docs/lstm_sequence_design.md` with implementation details and
    `docs/dev_log.md` with this entry.

### Commands and results

- `.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
  -> `Successfully installed ... torch-2.15.0+cpu`.
- `.venv\Scripts\python.exe -c "import importlib.metadata as m, torch; print(m.version('torch')); print(torch.cuda.is_available())"`
  -> `2.15.0+cpu`, `False`.
- `.venv\Scripts\python.exe -m ruff check src tests` -> `All checks passed!`.
- Targeted LSTM tests -> `8 passed in 7.14s`.
- `.venv\Scripts\python.exe -u src\training\train_lstm.py --max-applicants 5000 --epochs 2 --batch-size 128`
  -> train tensor `[4750, 64, 6]`, validation `[4708, 64, 6]`, test `[4722, 64, 6]`.
- Smoke mean loss: epoch 1 `1.2631999975756596`, epoch 2 `1.2444039536149878`;
  epoch seconds `12.342598099960014` and `9.359350400045514`.
- Smoke metrics: validation ROC-AUC `0.5568323213327258`, PR-AUC
  `0.10568711266101154`, F1 `0.16924564796905223`; test ROC-AUC
  `0.5727538648253758`, PR-AUC `0.11490777810947406`, F1
  `0.17391304347826086`; threshold `0.49`.
- Smoke peak memory: Python tracemalloc peak `116.81 MB`; Windows process peak
  working set `587.57 MB`; total elapsed `134.67520199995488 s`.
- Full suite: `382 passed, 10 skipped in 107.69s (0:01:47)`.

### Costs

- PyTorch download/install and all local training: `0 AWS credits`.
- No AWS API calls were made in this step.

### Not done

- Did not run full LSTM training; only the 5000-applicant smoke proof was run.
- Did not claim that `64` steps or the chosen hyperparameters are optimal.
- Did not commit data, model weights, scaler JSON generated from the real CSV,
  prediction CSVs, logs, or any other generated `models/local_lstm_v1/` artifact.
- Did not add torch to any API/Docker runtime requirements.

## 2026-11-30 - Full local LSTM training (`feat/lstm-model`)

### Steps

1. Stayed on `feat/lstm-model` and did not touch `main`.
2. Baseline safety first: showed the `src/training/train_xgboost.py` diff,
   explained that it only moves the unchanged split logic into
   `split_application_data()`, ran the existing XGBoost tests, and compared the
   function's real split IDs with `models/local_v2/validation_predictions.csv`
   and `models/local_v2/test_predictions.csv`. No XGBoost retraining occurred.
3. Added a disk cache under ignored `models/local_lstm_v1/cache/`, a checkpoint
   file per epoch, `--resume`, `--rebuild-cache`, and an ignored epoch log under
   `models/local_lstm_v1/logs/train_lstm_full.log`.
4. Added metadata contract validation plus focused tests for cache round-trip,
   checkpoint round-trip, and metadata validation.
5. Ran one full training job in the background with `--epochs 12 --patience 3`;
   no `--max-applicants`, no tuning, no test-set threshold search, and no AWS
   calls.
6. Verified final artifacts, SHA-256 agreement, validation-only threshold, epoch
   curve, and comparison against `models/local_v2` on the same split and on the
   same history-restricted test applicants.
7. Ran ruff and the full pytest suite. Updated `docs/lstm_sequence_design.md`
   and this log.

### Commands and results

- `git diff 337e256^ 337e256 -- src/training/train_xgboost.py` -> one added
  `split_application_data()` helper and `train()` calling it; no split logic
  values changed.
- Existing XGBoost tests -> `13 passed in 10.61s`.
- Real split ID compare -> `validation_ids_equal True n 46127`,
  `test_ids_equal True n 46127`, overlap `0`.
- Targeted LSTM tests after cache/resume changes -> `11 passed in 29.78s`, then
  `8 passed in 16.16s` after the assembly-timing change.
- Background run launched with
  `Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList @('-u','src\training\train_lstm.py','--epochs','12','--patience','3') ... -PassThru`
  -> PID `2436`; process ended normally.
- Full sequence assembly: `13293.268332700245 s`, Python tracemalloc peak
  `2753.62 MB`, Windows peak working set `3485.79 MB`.
- Split counts with safe history / no safe history:
  train `204220 / 11037`, validation `43718 / 2409`, test `43697 / 2430`.
  Totals: `291635` with history and `15876` without.
- Epochs completed: `12` of `12`; patience `3`; best epoch `12`; selected
  validation threshold `0.5700000000000001`.
- Epoch train loss decreased from `1.243413` to `1.217516`; validation loss
  decreased from `1.238222` to `1.216213`; validation ROC-AUC increased from
  `0.613798` to `0.639109` and PR-AUC from `0.127936` to `0.143612`.
- Final LSTM validation: ROC-AUC `0.6391092749181642`, PR-AUC
  `0.14361193273564926`, precision `0.15532503457814661`, recall
  `0.3143017072488105`, F1 `0.20790521151531982`.
- Final LSTM test: ROC-AUC `0.6308185563894777`, PR-AUC
  `0.14899537034000274`, precision `0.15519156024430872`, recall
  `0.3113338902812587`, F1 `0.20713293191292265`.
- XGBoost `models/local_v2` test: ROC-AUC `0.7560700206065816`, PR-AUC
  `0.23680797485855454`, precision `0.19301075268817205`, recall
  `0.5784103114930182`, F1 `0.2894383230314432`.
- Same history-restricted test applicants (`43697` IDs): XGBoost ROC-AUC
  `0.7523325579306178`, PR-AUC `0.23630779222833792`, precision
  `0.19260897613123215`, recall `0.582010582010582`, F1
  `0.28943359645478467`; LSTM metrics are the same as its full test metrics
  because its prediction CSV contains only applicants with safe history.
- Artifact SHA-256 agreement:
  `92add3f45daf31c34a3660fda800001578a79d9b48823ddc603705c90935c105`
  across `lstm_model.pt`, `model_metadata.json`, and
  `evaluation_results.json`; metadata contract validation passed.
- `.venv\Scripts\python.exe -m ruff check src tests` -> `All checks passed!`.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` ->
  `385 passed, 10 skipped in 98.55s (0:01:38)`.

### Costs

- Local CPU training, cache, checkpoints, logs, and all checks: `0 AWS credits`.
- No AWS API calls were made in this step.

### Not done

- Did not run a hyperparameter search; this was one run with the current model
  defaults, `12` epochs, patience `3`, seed `42`, and no test-set tuning.
- Did not claim the LSTM is better. On ROC-AUC, PR-AUC, precision, recall, and
  F1, it is worse than XGBoost on both the full split comparison and the
  history-restricted comparison.
- Did not commit data, caches, logs, model weights, scaler JSON generated from
  the real CSV, or prediction CSVs.
- Did not integrate the LSTM into the predictor/API or prove a serving fallback.

## 2026-11-30 - Saved-model comparison (`feat/model-comparison`)

### Steps

1. Created branch `feat/model-comparison` from clean `main`; the requested
   branch did not exist locally. No changes were made on `main`.
2. Read `docs/evaluation.md`, `docs/model_contract.md`,
   `docs/lstm_sequence_design.md`, `docs/dev_log.md`, both saved evaluation
   JSONs, both saved test prediction CSV headers, and the empty evaluation
   module files before changing code.
3. Implemented `src/evaluation/metrics.py`, `src/evaluation/comparison.py`,
   `src/evaluation/plots.py`, and `src/evaluation/evaluate_models.py`. The
   script reads saved test predictions only; it does not train models, add
   features, or change dashboard/API code.
4. Added `tests/unit/test_evaluation_comparison.py` with synthetic fixtures for
   metric layout, strict subset checks, paired-index reproducibility, and the
   no-imputation missing-prediction policy.
5. Generated `models/comparison_v1/comparison_results.json` and three PNG plots
   under ignored `models/comparison_v1/plots/`.
6. Updated `docs/evaluation.md` with protocol, real results, bootstrap tables,
   sanity checks, limitations, and future work.

### Commands and results

- Focused comparison tests before artifact generation -> `4 passed in 4.48s`.
- `.venv\Scripts\python.exe src\evaluation\evaluate_models.py` -> wrote
  `models/comparison_v1/comparison_results.json`; all eight sanity checks
  passed.
- `.venv\Scripts\python.exe -m ruff check src tests` -> `All checks passed!`.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` ->
  `389 passed, 10 skipped in 97.42s (0:01:37)`.
- History-only paired bootstrap: `1000` resamples, seed `42`, same indices for
  both models; all eight metric and difference intervals were valid and
  excluded zero for the difference.
- All-applicant rows: XGBoost `46127`; LSTM `43697` scored and `2430` missing.
  Missing LSTM rows were counted as negative decisions only for decision
  metrics; no probability was imputed.
- History-only rows: `43697` for both models, `0` label mismatches, strict
  subset check passed.
- Saved thresholds: XGBoost `0.5`; LSTM `0.5700000000000001`.

### Costs

- Local comparison, plots, tests, and lint: `0 AWS credits`.
- No AWS API calls were made in this step.

### Not done

- Did not retrain XGBoost or LSTM, add features, change thresholds, or use test
  data to fit a decision threshold.
- Did not claim the comparison isolates model type from input data; XGBoost uses
  application-form features and LSTM uses installment sequences.
- Did not treat weighted scores as calibrated probabilities; Brier and
  reliability tables are diagnostics only.
- Did not commit generated artifacts, plots, prediction CSVs, model files,
  caches, or logs.
