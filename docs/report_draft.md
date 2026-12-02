# Credit Risk Intelligence Platform: project report (draft)

## 1. Goal and scope

A cloud credit-risk platform on the Home Credit Default Risk dataset:
historical applications are replayed as a simulated stream, validated,
stored and processed on AWS, scored by two models (XGBoost and an LSTM),
and presented in a dashboard and through an AI assistant. The project
compares the two models fairly on the same held-out applicants.

Out of scope: a hybrid model, multi-agent systems, Kubernetes, real banking
integration, and automated lending decisions. Scores estimate the historical
probability of repayment difficulty (`TARGET = 1`); they are not approvals or
rejections.

The architecture diagram is in [`architecture.md`](architecture.md).

## 2. Data

- `application_train.csv`: 307,511 applications, 120+ application-form
  features, binary `TARGET` (about 8% positive).
- `installments_payments.csv`: payment history used to build ordered
  sequences for the LSTM.
- Split: stratified by applicant, seed 42, 70 / 15 / 15 (train / validation /
  test). The preprocessor is fitted on the training split only.
- `TARGET` never appears in replayed events, API payloads or agent tool
  output. Saved prediction files contain `y_true` for evaluation, and the API
  never reads that column.

## 3. Pipeline (simulated streaming)

1. **Producer** (`src/ingestion/kafka_producer.py`) replays selected
   applications (`--ids-file`) to the Kafka topic `loan-applications`. Every
   event carries a deterministic `event_id` (uuid5 of the applicant) and a
   simulated timestamp. `--invalid-count` adds deliberately invalid events
   for the dead-letter demo.
2. **Kafka**: Redpanda in Docker. Amazon MSK is not available in the Learner
   Lab.
3. **Consumer** (`src/ingestion/kafka_consumer.py`) validates each event.
   Valid events go to `s3://credit-risk-498265543404/raw/date=YYYY-MM-DD/`,
   and invalid ones go to `rejected/` and the DLQ topic
   `loan-applications-dlq`.
4. **Lambda** `credit-risk-lambda-parquet` (S3 trigger: prefix `raw/`,
   suffix `.json`) writes `processed/date=.../<event_id>.parquet` and
   publishes the `CreditRiskPipelineFailures` metric. The alarm is
   `credit-risk-pipeline-failures-alarm`.
5. **Scorer** (`src/inference/prediction_scorer.py`) reads new processed
   events and stores `predictions/date=.../<event_id>.json` with one record
   per model: `application_id, prediction_timestamp, default_risk_probability,
   model_name, model_version, status`, plus the risk band, reason and top
   features. It is idempotent: events that already have a prediction are
   skipped.
6. **API** (FastAPI) serves predictions, the comparison, stored predictions
   and pipeline status. The **dashboard** (Streamlit) and the **agent**
   (LangGraph + the Gemini API) read only the API.

Verified run, 2 December 2026 (S3, `scripts/demo_e2e.py --storage s3`,
31/31 checks passed). The run used four held-out test applicants that had
never been replayed (229777, 332138, 309839, plus 188319, who has no
installment history) and one deliberately invalid event:

- Producer: sent 5. Consumer: read 5, valid 4, rejected 1, failed 0.
- S3 counts: raw 51 → 55 and processed 49 → 53 (Lambda), rejected 6 → 7,
  DLQ topic +1 message, stored predictions 49 → 53.
- The scorer scored 4 new events and skipped the 49 that already had
  predictions; a second run scored 0.
- API examples:
  - 229777: XGBoost 0.6104 (HIGH, top feature `AMT_GOODS_PRICE`), LSTM
    0.4695 (MEDIUM);
  - 188319: `no_prediction (LSTM)`, reason `no_installment_history`, XGBoost
    fallback 0.5910.

The raw/ count also includes `raw/application_train.csv` (the SageMaker job's
input, not an event) and two events written on 29 November that never
reached processed/. Those two were most likely written while the trigger
still used the `raw/date=` prefix. They were left unchanged.

## 4. Models

| | XGBoost | LSTM |
|---|---|---|
| Input | application-form features (one row per applicant) | the 64 most recent installment payments, padded and masked |
| Version | `baseline-v2-local` | `local-v1` |
| Decision threshold (chosen on validation) | 0.50 | 0.57 |
| Serving | live in the API, explained with XGBoost `pred_contribs` (TreeSHAP, log-odds) | saved test-split scores (no torch in the API) |
| No score when | the applicant is unknown | no installment history, or the applicant is outside the test split (`no_prediction`, XGBoost fallback) |
| AWS | also trained as a SageMaker Processing job | local (CPU) |

## 5. Evaluation: XGBoost vs LSTM

Source: `models/comparison_v1/comparison_results.json`
(also `GET /models/comparison` and the dashboard's Model Comparison page).

Both models were scored on the same 43,697 held-out test applicants: those in
both saved test prediction files, i.e. with installment history. Of the
46,127 test applicants, 2,430 have no installment history and therefore no
LSTM score. Paired percentile bootstrap, 1,000 resamples, same resampled
indices for both models.

| Metric | XGBoost | LSTM | Difference (95% CI) |
|---|---|---|---|
| ROC-AUC | 0.7523 | 0.6308 | +0.1215 [0.1097, 0.1326] |
| PR-AUC | 0.2363 | 0.1490 | +0.0873 [0.0732, 0.1012] |
| Precision | 0.1926 | 0.1552 | +0.0374 [0.0288, 0.0457] |
| Recall | 0.5820 | 0.3113 | +0.2707 [0.2504, 0.2899] |
| F1 | 0.2894 | 0.2071 | +0.0823 [0.0706, 0.0935] |
| Precision at 50% recall | 0.2155 | 0.1217 | +0.0938 [0.0824, 0.1045] |
| Recall in top 10% | 0.3225 | 0.2139 | +0.1086 [0.0901, 0.1250] |
| Brier score (lower is better) | 0.1603 | 0.2281 | -0.0679 [-0.0697, -0.0661] |

XGBoost is better on all eight metrics, and every difference is significant.

How to read this result:
- The models differ in both input data and model type. The comparison shows
  which trained model scores these applicants better. It does not show
  whether the gap comes from the model type or from the data.
- Thresholds differ (each was chosen on validation), so the threshold
  metrics are not at a matched operating point.
- The scores come from class-weighted training and are not calibrated
  probabilities.

## 6. Dashboard

Six pages: Overview, Live Predictions & Pipeline, Application Explorer, Model
Comparison, XGBoost Evaluation, AI Assistant (see [`dashboard.md`](dashboard.md)).
All values come from the API. A missing artifact shows "not available",
replayed data carries the "Simulated streaming (historical replay)" label, and
synthetic mock data needs an explicit flag (`CREDIT_RISK_ENABLE_MOCK=1`) and
shows a red banner.

## 7. AI assistant

A LangGraph agent with six allowlisted tools: `get_dashboard_metrics`,
`get_application_details`, `get_prediction`, `explain_prediction`,
`get_model_comparison`, `generate_report`.

- The LLM is the **Gemini API (free tier)**, reached through its
  OpenAI-compatible endpoint. The model is `gemini-2.5-flash-lite` with
  minimal reasoning effort; if a call fails, the agent moves on to
  `gemini-3.5-flash-lite`. **Ollama (`qwen2.5:3b`) is the offline fallback.**
  Bedrock is denied in the lab.
- Only the fields a question needs are sent to the model. The model sees the
  question with application IDs removed, plus a trimmed payload for
  questions without an answer template. Applicant records are never sent.
- The LLM routes the question; Python extracts and validates the
  application ID, so the LLM never sees it.
- The LLM chooses the tool. Answers for the five core questions (metrics,
  comparison, prediction, explanation, report) are then built from the
  retrieved values without the LLM. Questions without such a template are
  answered by the LLM from a trimmed payload that holds only the fields the
  question needs. This design came from the live evaluation: when the 3B
  model wrote the answers, it mis-copied a count (4,612 instead of 46,127)
  and reversed the comparison caveat.
- Evaluation: five questions with expected facts read from the API. See
  [`AGENT_EVALUATION.md`](AGENT_EVALUATION.md) for the results and latency.

## 8. How the Definition of Done is proven

`scripts/demo_e2e.py --storage s3` picks fresh held-out applicants, replays
them with one invalid event, and checks every link:
- raw -> processed -> stored predictions;
- rejected + DLQ;
- the scorer is idempotent;
- the API returns XGBoost with an explanation, plus the LSTM score or
  no_prediction with the fallback;
- the dashboard views render from the API and show the new events;
- the agent passes the five questions and generates a report.

The evidence is written to `reports/demo_e2e/last_run.json`.

## 9. Honest limitations

- **Simulated streaming.** Events are historical applications replayed
  through Kafka, not live traffic. Redpanda runs locally because MSK is
  blocked in the Learner Lab.
- **SageMaker.** `CreateTrainingJob` is denied, so the XGBoost baseline ran as
  a SageMaker Processing job. Batch Transform could not be used (quota 0 for
  `ml.m5.large`), so batch scoring runs locally. No endpoint is deployed.
- **Bedrock** `InvokeModel` is denied (`AccessDeniedException`), so the
  assistant uses the Gemini API free tier. This tier has rate limits and can
  be overloaded (HTTP 503 seen on 2 December), which is why the agent fails
  over to a second model. Ollama on the CPU-only laptop is the offline
  fallback; there, answers take about 8 s.
- **External LLM.** Questions leave the machine for Google's API. Application
  IDs and applicant records are not sent; metrics and comparison answers are
  built locally from the artifacts.
- **Lambda trigger.** A notification filter with prefix `raw/date=` never
  delivered events; the trigger uses prefix `raw/` with suffix `.json`, which
  works for the `raw/date=.../` keys.
- **LSTM** is weaker on every metric and uses different input data, so the
  comparison does not settle model type. It is batch-scored on the test split
  and not computed live: applicants outside that split, or without installment
  history, get `no_prediction` and the XGBoost fallback.
- **Explanations** exist for XGBoost only; they describe associations, not
  causes.
- **Report period.** The application snapshot and the saved evaluation have
  no timestamps, so a report's period filter applies only to stored
  predictions (by scoring time).
- **Security and deployment.** The API has no authentication and is meant
  for localhost. The Docker/ECS files were not updated in this run (no model
  mounts, `curl` health checks).
- **Agent evaluation.** It checks that the expected facts appear and that
  routing is correct; it cannot prove that no wrong claim appears. The
  answers were also read by hand: see `AGENT_EVALUATION.md`.

## 10. Reproduce

See the README section "Run the demo" and [`demo_script.md`](demo_script.md).
