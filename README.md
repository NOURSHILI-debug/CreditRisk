# Credit Risk Intelligence Platform

An end-to-end, cloud-based credit risk intelligence platform combining **data engineering, machine learning, real-time event simulation, interactive visualization, and LLM-powered analytics**.

The project aims to analyze credit applications, estimate repayment difficulty, compare predictive models, and provide explainable insights through an interactive dashboard and an AI-powered assistant.

---

## Project Overview

The platform uses the [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) to develop a complete credit risk analysis pipeline.

It combines two machine learning approaches:

- **XGBoost:** Predicts credit default risk using structured application data.
- **PyTorch LSTM:** Models ordered repayment-history sequences to investigate the additional predictive value of historical payment behavior.

Historical application records will be replayed as simulated streaming events through Kafka, processed and stored using cloud data services, and made available to the prediction and application layers.

The final platform will provide risk statistics, model comparisons, application-level predictions, prediction explanations, and AI-generated analytical reports.

## Architecture

```text
                 Home Credit Dataset
                         |
                         v
                 Kafka Event Streaming
                 (Historical Replay)
                         |
                         v
                Data Ingestion Layer
                         |
                         v
              Validation & Processing
                         |
                         v
                  AWS S3 Storage
                 Raw / Processed
                         |
                +--------+--------+
                |                 |
                v                 v
             XGBoost           PyTorch LSTM
          Tabular Data       Payment Sequences
                |                 |
                +--------+--------+
                         |
                         v
                 Model Evaluation
                         |
                         v
                  Amazon SageMaker
                 (Where Feasible)
                         |
                         v
                FastAPI Prediction API
                         |
                +--------+--------+
                |                 |
                v                 v
             Streamlit         AI Agent
             Dashboard       LangGraph /
                             LangChain
```

*Historical replay represents simulated streaming, not live banking transactions.*

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Dataset | Home Credit Default Risk |
| Event streaming | Apache Kafka |
| Data processing | Pandas, NumPy |
| Cloud storage | Amazon S3 |
| Cloud processing | AWS Lambda / AWS Glue |
| Tabular ML | XGBoost |
| Sequential ML | PyTorch LSTM |
| Cloud ML | Amazon SageMaker |
| Dashboard | Streamlit |
| AI agent | LangGraph / LangChain |
| Explainability | SHAP |
| Testing | Pytest |
| Code quality | Ruff, Black, pre-commit |
| Version control | Git, GitHub |

## Dataset

The project uses the Home Credit Default Risk dataset.

Initial development focuses on:

- `application_train.csv`: Main application dataset containing applicant features and the prediction target.
- `installments_payments.csv`: Historical repayment information used to investigate sequential modeling.

### Prediction Target

The target variable is `TARGET`:

- `1`: Repayment difficulty.
- `0`: No defined repayment difficulty.

### Evaluation Strategy

Both models will be evaluated using the same held-out applicants.

Evaluation metrics:

- ROC-AUC
- PR-AUC
- Precision
- Recall
- F1-score

The modeling process will account for class imbalance, target leakage, feature availability at prediction time, and reproducibility.

## Repository Structure

```text
credit-risk-intelligence-platform/
│
├── .github/
│   └── workflows/
│
├── configs/
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│
├── schemas/
│
├── src/
│   ├── ingestion/
│   ├── processing/
│   ├── storage/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   ├── dashboard/
│   └── agent/
│
├── aws/
│   ├── glue/
│   ├── lambda/
│   └── sagemaker/
│
├── artifacts/
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── docs/
│
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── Makefile
└── README.md
```


## Development Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-intelligence-platform.git

cd credit-risk-intelligence-platform
```

### 2. Create a virtual environment

```bash
py -3.11 -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt

pip install -r requirements-dev.txt
```

### 4. Install pre-commit hooks

```bash
pre-commit install
```

### 5. Run tests

```bash
pytest
```

Kafka event replay: see [`docs/kafka_producer.md`](docs/kafka_producer.md).

Kafka event consumption: see [`docs/kafka_consumer.md`](docs/kafka_consumer.md).

### 6. Run the API

The FastAPI prediction service loads `models/local_v2/` and
`data/raw/application_train.csv` at startup.

PowerShell:

```powershell
.venv\Scripts\python.exe -m uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

Check readiness at `http://127.0.0.1:8000/health`.

### 7. Run the real-data dashboard

In a second PowerShell window, from the project root:

```powershell
$env:CREDIT_RISK_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. Start Streamlit from the project root so it
reads `.streamlit/config.toml`: the dashboard uses one light theme, whatever
the browser or OS prefers (the CSS also keeps text readable if Streamlit's
dark theme is active). Dashboard data comes from the FastAPI service;
there is no synthetic-data fallback. Applicant browsing omits the sensitive
`TARGET` column and is paginated. The Overview's prediction distributions are
derived from the saved validation/test model-prediction artifacts, not from all
applications in the source dataset.

Pages: Overview, Live Predictions & Pipeline (stored predictions for replayed
events + pipeline status), Application Explorer (XGBoost + LSTM scores and the
XGBoost explanation), Model Comparison (XGBoost vs LSTM on the same test
applicants), XGBoost Evaluation, AI Assistant. Mock data is available only
when the dashboard starts with `CREDIT_RISK_ENABLE_MOCK=1`, and then shows a
red banner. See [`docs/dashboard.md`](docs/dashboard.md).

Select **AI Assistant** in the dashboard sidebar to ask questions through the
existing LangGraph agent. It can retrieve application details, dashboard
metrics, model comparisons, predictions, prediction explanations, and reports.
Applicant-specific answers continue through the agent's local privacy controls;
the dashboard does not call data endpoints directly for chat answers.

The assistant uses the **Gemini API (free tier)** through its
OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`).
Put the key in the project's `.env` as `GEMINI_API_KEY`: the agent reads that
single variable from `.env` when the environment does not set it, and never
logs it. Then start the dashboard with:

```powershell
$env:AGENT_LLM_PROVIDER = "gemini"
# optional: $env:AGENT_LLM_MODEL = "gemini-3.5-flash-lite"; $env:GEMINI_FALLBACK_MODELS = ""
```

The default model is `gemini-2.5-flash-lite` with minimal reasoning effort.
If a call fails, for example with HTTP 503 when the free tier is overloaded,
the agent retries once and then moves on to `gemini-3.5-flash-lite`.

**Ollama is the offline fallback** (`AGENT_LLM_PROVIDER=ollama`, which is also
the code default, so a fresh clone or CI never calls an external API). Pull
`qwen2.5:3b` once, or `qwen2.5:1.5b` for more speed.

**Only the fields a question needs are sent to the model.**
- The LLM chooses the tool from the question. Application IDs are removed
  from the question and validated in Python.
- Answers about metrics, the model comparison, predictions, explanations
  and reports are built from the retrieved values, so no applicant record and
  no number goes through the model.
- Other questions send a trimmed payload.

OpenAI remains configurable (`AGENT_LLM_PROVIDER="openai"`) but is not used.
Bedrock is not used (access is denied in the AWS Learner Lab). Answers about
metrics, the model comparison, predictions, explanations and reports are built
from the retrieved values, so no number is re-typed by the model. Live results
are in [`docs/AGENT_EVALUATION.md`](docs/AGENT_EVALUATION.md). The assistant keeps a
visible transcript in the current Streamlit session. The agent receives each
new question plus its existing minimal application-follow-up context, not the
full transcript. Missing application data or XGBoost artifacts are reported as
unavailable; no sample data is substituted.

See [`docs/api.md`](docs/api.md) for endpoint details and environment variables.

> The API returns applicant-derived data. Run it on localhost only;
> authentication is required before any real deployment.

## Run the demo

For a live presentation, three scripts do everything (PowerShell, project root):

```powershell
.\scripts\start_demo.ps1   # AWS check, Redpanda + topics, API and dashboard windows, warm-up
.\scripts\run_demo.ps1     # replay fresh applicants end to end (demo_e2e.py, PASS/FAIL lines only)
.\scripts\stop_demo.ps1    # stop the API, the dashboard and Ollama
```

`start_demo.ps1` reads only the agent settings from `.env` (never the keys'
values, never printed), stops if the AWS keys expired, and stops Ollama when
the assistant uses Gemini. The step-by-step talk track and Plan B are in
[`docs/demo_script.md`](docs/demo_script.md).

The manual steps below do the same thing.

One command proves the whole flow on real data: replay, validation, S3,
Lambda, scoring, API, dashboard views and the agent. It needs:
- Docker (Redpanda) and the API;
- `GEMINI_API_KEY` in `.env` (or Ollama running for the offline fallback);
- valid AWS Learner Lab keys (check them with `aws sts get-caller-identity`).

```powershell
# 1. Kafka
docker start redpanda

# 2. API on the S3 data (window 1)
$env:PYTHONPATH = "src"; $env:CREDIT_RISK_BUCKET = "credit-risk-498265543404"
.venv\Scripts\python.exe -m uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000

# 3. End-to-end proof (window 2)
$env:AGENT_LLM_PROVIDER = "gemini"
.venv\Scripts\python.exe scripts\demo_e2e.py --storage s3

# 4. Dashboard for the video (window 3)
$env:CREDIT_RISK_API_URL = "http://127.0.0.1:8000"; $env:AGENT_LLM_PROVIDER = "gemini"
.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

`demo_e2e.py` picks held-out test applicants that were never replayed, plus
one without installment history. It replays them with one invalid event and
checks every link, printing PASS or FAIL for each:
- the counts grow in raw/, processed/ (Lambda), rejected/ and the DLQ topic;
- the predictions are stored, and a second scorer run stores nothing;
- the API returns XGBoost with its explanation, plus the LSTM score or
  `no_prediction` with the fallback;
- the dashboard views render from the API and show the new events;
- the agent passes the five evaluation questions.

The evidence is written to `reports/demo_e2e/last_run.json`. Without AWS, use
`--storage local` (and start the API without `CREDIT_RISK_BUCKET`); the local
runner then plays the Lambda's part. Add `--skip-agent` when no LLM is
available.

- Demo script (live, 6-8 min, plus a 2-minute video cut): [`docs/demo_script.md`](docs/demo_script.md)
- Architecture: [`docs/architecture.md`](docs/architecture.md)
- Report draft with limitations: [`docs/report_draft.md`](docs/report_draft.md)


## Project Deliverables

1. End-to-end simulated streaming and machine learning pipeline.
2. XGBoost and LSTM model comparison.
3. Cloud-based data storage and processing architecture.
4. Interactive Streamlit dashboard.
5. AI agent connected to actual project data.
6. Technical documentation and architecture diagram.
7. Two-minute project demonstration.
8. Ten-minute final presentation.

## Engineering Principles

- **Reproducibility:** Versioned configurations, dependencies and experiments.
- **Data integrity:** Validate incoming events and processed datasets.
- **Leakage prevention:** Use only information available at prediction time.
- **Modularity:** Separate ingestion, processing, training, evaluation and inference.
- **Explainability:** Provide evidence-based model explanations where available.
- **Cost awareness:** Prefer local development and provision cloud resources only when necessary.
- **Collaboration:** Use feature branches, pull requests and documented interfaces.



**Project Status:** Local FastAPI and real-data dashboard integration; AWS deployment and authentication are not implemented.

**Domain:** Credit Risk Analytics · Machine Learning · Data Engineering · Cloud Computing · Generative AI
