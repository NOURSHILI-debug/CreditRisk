# Dashboard

Streamlit app: `src/dashboard/app.py`. Every number on every page comes from
the FastAPI service (`CREDIT_RISK_API_URL`), which reads the real artifacts.
When an artifact or endpoint is missing, the page says "not available"; it
never shows a substitute number.

## Pages

| Page | Data source (API) | What it shows |
|---|---|---|
| Overview | `/health`, `/applications` (count), `/model/evaluation` (saved test-split predictions summary), `/models`, `/pipeline/status` | Application count, saved test-split risk distribution, model status, pipeline counts (raw / processed / stored predictions / rejected) |
| Live Predictions & Pipeline | `/pipeline/status`, `/predictions` | Pipeline status, and the feed of predictions stored by the scorer for replayed events (XGBoost and LSTM, newest first), with filters by model, row count and application ID |
| Application Explorer | `/applications`, `/applications/{id}`, `/applications/{id}/prediction?model=xgboost\|lstm` | Applicant record (no `TARGET`), live XGBoost score with top contributing features (`pred_contribs`), and the LSTM batch score or `no_prediction (LSTM)` with its reason and the XGBoost fallback |
| Model Comparison | `/models/comparison` | XGBoost vs LSTM on the same held-out applicants (`comparison_results.json`): metric bars, confusion matrices, paired-bootstrap differences with 95% CIs, limitations |
| XGBoost Evaluation | `/model/evaluation` | The XGBoost evaluation artifact in detail |
| AI Assistant | LangGraph agent (see `docs/agent_use_cases.md`) | Questions answered from the same API data |

Pages that show replayed data carry the label **"Simulated streaming
(historical replay)"**.

## Mock mode

Mock (synthetic) data is off unless the dashboard starts with
`CREDIT_RISK_ENABLE_MOCK=1`. Without the flag, the data-source selector is
hidden and the app always uses the API. With the flag, a red banner on every
page says the data is synthetic. Never set it for a demo or a deployment.

## S3 mode and latency

With `CREDIT_RISK_BUCKET` set, the API reads pipeline status and stored
predictions from S3. One S3 request takes about 1 s from the lab machine, so:

- `/pipeline/status` counts every object from the bucket listing, but reads
  only the 6 most recently written objects to find the latest event timestamp;
- `/predictions` reads each stored prediction document once (documents are
  immutable) and lists new keys on each refresh;
- a background thread refreshes both every 10 s (default on with S3;
  `CREDIT_RISK_BACKGROUND_REFRESH=false` turns it off), so requests are
  answered from memory in a few milliseconds.
