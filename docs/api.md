# Credit Risk Intelligence API

FastAPI service that loads the XGBoost artifacts and application dataset and
serves predictions, applications, model metadata, evaluation rows and SHAP
explanations.

The authoritative endpoint, status, error and schema definitions live in
[`docs/api_contract.md`](api_contract.md). This page is only a quick start.

> **WARNING**
> Responses contain applicant-derived data. Run the service on localhost only.
> Authentication and authorization are required before any real deployment.

## Start the service (PowerShell)

```powershell
.venv\Scripts\python.exe -m uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

The first startup loads the application CSV and model artifacts, so readiness
can take several seconds. Check `GET /health` before sending requests.

## Start the dashboard (second PowerShell window)

```powershell
cd C:\path\to\CreditRisk
.venv\Scripts\Activate.ps1
$env:CREDIT_RISK_API_URL = "http://127.0.0.1:8000"
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The dashboard has no mock or offline data mode:
when the API cannot be reached, it displays an explicit connection error.
Applicant lists are paginated and omit `TARGET`.

## Quick checks

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/applications?fields=SK_ID_CURR,TARGET,AMT_CREDIT`&limit=2 | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"application_id":120321}' | ConvertTo-Json
```

Interactive documentation is served at `http://127.0.0.1:8000/docs`; the
generated OpenAPI document is committed at [`docs/openapi.json`](openapi.json).

## Two models, comparison and stored predictions

| Endpoint | What it returns |
|---|---|
| `GET /applications/{id}/prediction?model=xgboost&include_explanation=true` | Live XGBoost probability on the applicant's full application record, plus the top contributing features (XGBoost `pred_contribs`). |
| `GET /applications/{id}/prediction?model=lstm` | The saved LSTM score for a held-out **test** applicant. Otherwise `status: no_prediction` with `reason` = `no_installment_history` or `not_in_batch_scored_split`, and `fallback` = the XGBoost prediction. |
| `POST /predict?model=lstm` | Same as above for `{"application_id": ...}`; feature payloads are rejected (422) because the LSTM is batch-scored, not live. |
| `GET /models/comparison` | XGBoost vs LSTM on the same held-out test applicants, read from `models/comparison_v1/comparison_results.json` (metrics, paired bootstrap, limitations). No local paths are exposed. |
| `GET /predictions?limit=50&model=lstm&application_id=...` | Predictions stored by the scorer for replayed events, labelled "Simulated streaming (historical replay)". |
| `GET /pipeline/status` | raw / processed / rejected / **predictions** counts from S3 (`CREDIT_RISK_BUCKET` set) or `local_lake/`. |

The LSTM is never loaded in the API (no torch). It reads only `SK_ID_CURR` and
`probability` from `models/local_lstm_v1/test_predictions.csv`; the outcome
column in that file is never read.

### Prediction loop

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'src')
$env:CREDIT_RISK_BUCKET = "credit-risk-498265543404"   # omit for the local lake
# score every processed event that has no stored prediction yet (idempotent)
.venv\Scripts\python.exe src\inference\prediction_scorer.py --storage s3
# keep scoring new events every 15 s
.venv\Scripts\python.exe src\inference\prediction_scorer.py --storage s3 --watch 15
# offline: run the Lambda logic on local_lake/raw, then score locally
.venv\Scripts\python.exe src\lambda_processing\local_runner.py
.venv\Scripts\python.exe src\inference\prediction_scorer.py --storage local
```

Each processed event becomes `predictions/date=YYYY-MM-DD/<event_id>.json`
with one record per model: `application_id`, `prediction_timestamp`,
`default_risk_probability`, `model_name`, `model_version`, `status` (plus
`risk_level`, `reason`, `threshold`, and `top_features` for XGBoost). Events
carry 13 application fields; the scorer joins the full application record by
`SK_ID_CURR`, and `TARGET` is dropped before scoring.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `CREDIT_RISK_MODEL_DIR` | `models/local_v2` | Model artifact directory. Relative values resolve against the project root. |
| `CREDIT_RISK_APPLICATION_DATA` | `data/raw/application_train.csv` | Application CSV with `SK_ID_CURR`. Relative values resolve against the project root. |
| `CREDIT_RISK_CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Comma-separated allowed dashboard origins. |
| `CREDIT_RISK_LOG_LEVEL` | `INFO` | Python log level. |
| `CREDIT_RISK_LSTM_DIR` | `models/local_lstm_v1` | Saved LSTM batch scores + metadata. |
| `CREDIT_RISK_COMPARISON_PATH` | `models/comparison_v1/comparison_results.json` | Saved model comparison artifact. |
| `CREDIT_RISK_BUCKET` | unset | When set, pipeline status and stored predictions use this S3 bucket instead of `local_lake/`. |
| `CREDIT_RISK_API_URL` | `http://127.0.0.1:8000` | Dashboard base URL for the FastAPI service. |

The service has no authentication. Bind it to loopback only and do not expose
applicant data to a network or public deployment until authentication and
authorization are implemented.
