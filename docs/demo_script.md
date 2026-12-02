# Two-minute demo script

Every number on screen comes from the running system. The script below says
where to look; it does not quote numbers you should read out from memory.

## Before recording (about 10 minutes)

1. Start the AWS Learner Lab session (keys last about 4 hours); check with
   `aws sts get-caller-identity`.
2. Start the local services (four PowerShell windows, project root):

```powershell
# 1. Kafka (Redpanda)
docker start redpanda

# 2. API on S3 data
$env:PYTHONPATH = "src"; $env:CREDIT_RISK_BUCKET = "credit-risk-498265543404"
.venv\Scripts\python.exe -m uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000

# 3. Dashboard
$env:CREDIT_RISK_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501

# 4. The assistant uses the Gemini API: GEMINI_API_KEY in .env, and
#    $env:AGENT_LLM_PROVIDER = "gemini" in the dashboard window
```

3. Run the end-to-end proof once. It replays fresh held-out applicants,
   so the counts grow during the video:

```powershell
.venv\Scripts\python.exe scripts\demo_e2e.py --storage s3
```

   Note the replayed application IDs it prints (one has no installment
   history). Keep this terminal visible for scene 2.
4. Warm up the assistant: ask it one question so the model is loaded.
   On this CPU-only laptop, applicant questions take about 15 s and
   comparison or metrics questions take longer. Ask them before recording, or
   cut the wait in editing.
5. Close other heavy apps: the machine has 8 GB RAM.

## Script (2:00)

| Time | Screen | Say |
|---|---|---|
| 0:00-0:15 | `docs/architecture.md` diagram | "Historical Home Credit applications are replayed through Kafka as a simulated stream. Valid events land in S3, a Lambda turns them into Parquet, and a scorer stores predictions from two models: XGBoost and an LSTM." |
| 0:15-0:40 | Terminal with the `demo_e2e.py` output | "This run replayed three held-out applicants and one without payment history, plus one invalid event. Valid events went raw, then processed, then stored predictions. The invalid event went to rejected and the dead-letter queue. Running the scorer twice stores nothing new: it is idempotent." |
| 0:40-1:00 | Dashboard, **Live Predictions & Pipeline** | Point at the "Simulated streaming (historical replay)" banner, the pipeline counts, and the new applicants at the top of the feed with both model scores. |
| 1:00-1:25 | **Application Explorer**: first replayed ID, then the no-history ID | "XGBoost scores this applicant live and explains the score with its top contributing features. The LSTM score comes from its batch-scored test split. This applicant has no installment history, so the LSTM returns no prediction and XGBoost is the fallback." |
| 1:25-1:45 | **Model Comparison** | "Both models were evaluated on the same held-out applicants. XGBoost is better on every metric, and the bootstrap differences are significant. The models use different inputs, so this does not prove which model type is better." |
| 1:45-2:00 | **AI Assistant**: "Explain the prediction for application <ID>", then "Generate a 30 day credit risk report" | "The assistant uses the Gemini API to choose the right tool. Its answers are built only from the platform's data, and only the fields a question needs are sent to the model." |

## If something fails on camera

- Dashboard says "not available": the API is not running or AWS keys expired.
  Restart the API after refreshing the keys.
- The feed misses the new events: wait 10 s (background refresh), then click
  **Refresh data** in the sidebar.
- The assistant says it could not complete the request: the Gemini free
  tier may be rate-limited or overloaded. Ask again, or restart Streamlit with
  `$env:AGENT_LLM_PROVIDER = "ollama"` (offline fallback, with Ollama running).
- Open http://127.0.0.1:8501/ (the root URL). Refreshing on a page-specific
  URL can show a `ModuleNotFoundError`.
