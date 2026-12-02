# Architecture

Credit Risk Intelligence Platform: historical Home Credit applications are
replayed as a simulated stream, validated, stored in S3, processed by Lambda,
scored by two models, and served to a dashboard and an AI assistant.
Everything shown to users comes from saved artifacts or live model output;
no number is hard-coded.

## End-to-end flow

```mermaid
flowchart LR
    subgraph LOCAL["Local machine (Windows, CPU only)"]
        CSV["application_train.csv<br/>(historical, TARGET never sent)"]
        PROD["Kafka producer<br/>replay --ids-file"]
        RP[("Redpanda (Kafka API)<br/>topic loan-applications")]
        CONS["Kafka consumer<br/>event validation"]
        DLQ[("DLQ topic<br/>loan-applications-dlq")]
        SCORER["Prediction scorer<br/>idempotent per event_id"]
        API["FastAPI :8000"]
        DASH["Streamlit dashboard :8501"]
        AGENT["LangGraph agent<br/>Gemini API (Ollama offline fallback)"]
        XGB["models/local_v2<br/>XGBoost"]
        LSTM["models/local_lstm_v1<br/>saved test-split scores"]
        CMP["models/comparison_v1<br/>comparison_results.json"]
    end

    subgraph AWS["AWS Learner Lab, us-east-1"]
        RAW[("S3 raw/date=.../event.json")]
        REJ[("S3 rejected/")]
        LAMBDA["Lambda credit-risk-lambda-parquet<br/>trigger: raw/ *.json"]
        PROC[("S3 processed/date=.../event.parquet")]
        PRED[("S3 predictions/date=.../event.json")]
        CW["CloudWatch metric<br/>CreditRiskPipelineFailures + alarm"]
    end

    CSV --> PROD -->|"Simulated streaming (historical replay)"| RP --> CONS
    CONS -->|valid| RAW
    CONS -->|invalid| REJ
    CONS -->|invalid| DLQ
    RAW --> LAMBDA --> PROC
    LAMBDA --> CW
    PROC --> SCORER
    XGB --> SCORER
    LSTM --> SCORER
    SCORER -->|"XGBoost live + LSTM batch score / no_prediction"| PRED
    XGB --> API
    LSTM --> API
    CMP --> API
    RAW -.counts.-> API
    PROC -.counts.-> API
    REJ -.counts.-> API
    PRED --> API
    API --> DASH
    API --> AGENT
    AGENT --> DASH
```

`CREDIT_RISK_BUCKET` switches the consumer, scorer and API between S3 and the
local mirror `local_lake/` (same key layout; `lambda_processing.local_runner`
plays the Lambda's role locally).

## Models and evaluation

```mermaid
flowchart TB
    DATA["Home Credit data<br/>application_train.csv, installments_payments.csv"]
    SPLIT["Stratified split, seed 42<br/>70 / 15 / 15 by applicant"]
    XGBT["XGBoost<br/>application-form features<br/>(local; also a SageMaker Processing job)"]
    LSTMT["PyTorch LSTM<br/>64 most recent installments, padding + mask"]
    TEST["Same held-out test applicants"]
    EVAL["Comparison: ROC-AUC, PR-AUC, precision, recall, F1<br/>paired bootstrap (1000)"]
    DATA --> SPLIT
    SPLIT --> XGBT --> TEST
    SPLIT --> LSTMT --> TEST
    TEST --> EVAL
```

- XGBoost (`baseline-v2-local`, threshold 0.50) is served live: the API looks
  up the applicant's full application row by `SK_ID_CURR` (TARGET dropped) and
  explains each score with XGBoost `pred_contribs` (TreeSHAP, log-odds).
- The LSTM (`local-v1`, threshold 0.57) is served from its saved test-split
  scores, so the API needs no torch. Applicants without installment history,
  or outside the test split, get `no_prediction (LSTM)` with the reason, and
  XGBoost is the fallback.
- The comparison uses the 43,697 test applicants that both models scored.
  The models use different input data, so it does not show which model type
  is better in general.

## Serving

| Component | Reads | Serves |
|---|---|---|
| FastAPI (`src/api`) | models, comparison artifact, S3 or `local_lake` | predictions (`model=xgboost\|lstm`), `/models/comparison`, `/predictions`, `/pipeline/status`, applications |
| Streamlit (`src/dashboard`) | the API only | Overview, Live Predictions & Pipeline, Application Explorer, Model Comparison, XGBoost Evaluation, AI Assistant |
| Agent (`src/agent`) | the API, through the dashboard data layer | answers and reports; the LLM chooses the tool, and the answers for metrics, comparison, predictions, explanations and reports are built from the retrieved values |

## Why these choices (Learner Lab constraints)

| Need | Used | Because |
|---|---|---|
| Kafka | Redpanda in Docker | Amazon MSK is blocked in the Learner Lab (`ListClustersV2` AccessDenied) |
| Model training on AWS | SageMaker Processing job | `CreateTrainingJob` is denied; a Processing job runs the same XGBoost container |
| Batch scoring on AWS | local scorer | Batch Transform quota for `ml.m5.large` is 0 (`ResourceLimitExceeded`) |
| LLM | Gemini API free tier (OpenAI-compatible endpoint); Ollama offline fallback | Bedrock `InvokeModel` is denied (`AccessDeniedException`) |
| Lambda trigger | prefix `raw/`, suffix `.json` | a `raw/date=` prefix filter never delivered events |
