# Live demo script (6-8 minutes)

Every number on screen comes from the running system: S3, the saved model
artifacts and the API. Read the numbers off the screen; the ones in this
script are only examples from the rehearsal on 2 December 2026.

## Before you present (5 minutes)

1. Start the AWS Learner Lab session (keys last about 4 hours).
2. In PowerShell, at the project root:

   ```powershell
   .\scripts\start_demo.ps1
   ```

   It checks the AWS keys (and stops with a clear message if they expired).
   It then starts Docker/Redpanda and the Kafka topics, and opens two windows:
   **Credit Risk API** and **Credit Risk dashboard**. It waits until both
   answer, opens the dashboard in the browser and asks the assistant one
   warm-up question. Expect `Demo ready in ~60 s`. Leave the two windows
   open; each restarts its server by itself if it stops.
3. Open three browser tabs, in this order:
   1. the architecture diagram:
      https://github.com/NOURSHILI-debug/CreditRisk/blob/main/docs/architecture.md
   2. the dashboard: http://127.0.0.1:8501/ (always the root URL);
   3. the API docs: http://127.0.0.1:8000/docs
4. Keep a terminal at the project root with `.\scripts\run_demo.ps1` typed
   and not yet run.
5. Close heavy apps (8 GB RAM). Ollama must not be running: start_demo
   stops it, because the assistant uses the Gemini API.

## The demo

| # | Time | Click | What appears | Say |
|---|---|---|---|---|
| 1 | 0:00-0:45 | Tab 1: architecture diagram | Mermaid flow: CSV, Kafka producer, Redpanda, consumer, S3 raw/, Lambda, processed/, scorer, predictions, API, dashboard, assistant | "Historical Home Credit applications are replayed through Kafka as a simulated stream; valid events go to S3, a Lambda turns them into Parquet, and a scorer stores predictions from two models, XGBoost and an LSTM." |
| 2 | 0:45-1:10 | Tab 2: dashboard, sidebar **Live Predictions & Pipeline** | The "Simulated streaming (historical replay)" banner and four counts: Raw events, Processed (Lambda), Stored predictions, Rejected (DLQ). For example 63 / 61 / 61 / 9. | "These counts are read live from the S3 bucket; I'll now replay new applicants and we'll watch them grow." |
| 3 | 1:10-2:40 | Terminal: run `.\scripts\run_demo.ps1` | Green `[PASS]` lines: preflight, the fresh applicant IDs ("scored by both models: [...]; no installment history: ..."), replay through Kafka, consumer validation, Lambda, rejected + DLQ, stored predictions, idempotent scorer. Then API, dashboard and agent checks, ending with `31/31 checks passed -> DONE` after about 2.5 minutes. | "The script replays three unseen test applicants, one without payment history and one deliberately invalid event. The invalid one goes to rejected and the dead-letter queue. Running the scorer twice stores nothing new, so it's idempotent." **Write down the first applicant ID and the no-history ID.** |
| 4 | 2:40-3:05 | Dashboard: **Refresh data** in the sidebar, stay on **Live Predictions & Pipeline** | Counts are now higher: raw +4, processed +4, stored predictions +4, rejected +1 | "Four valid events went raw, then processed, then scored; the invalid one was rejected." |
| 5 | 3:05-3:35 | Sidebar **Overview** | Portfolio summary (307,511 applications, 46,127 test predictions, risk bands), risk distribution chart, pipeline status with the simulated-streaming label | "The overview summarises the portfolio and the saved test-split predictions; the risk bands are model output, not lending decisions." |
| 6 | 3:35-4:20 | Sidebar **Model Comparison** | Tiles: 43,697 test applicants, ROC-AUC 0.752 / 0.631, PR-AUC 0.236 / 0.149, bootstrap wins XGBoost 8 of 8; bar chart, confusion matrices, bootstrap intervals, limitations | "Both models were scored on the same 43,697 held-out applicants. XGBoost wins all eight metrics, and the paired bootstrap says every gap is significant. But they use different input data, so this doesn't prove which model type is better." |
| 7 | 4:20-5:20 | Sidebar **Application Explorer**: type the first replayed ID in "Search by application ID", then **Apply search and filters**, **Load applicant details**, **Run XGBoost + LSTM predictions and explanation**. Repeat with **188319**. | Replayed ID: application, financial and demographic fields; XGBoost probability and risk band; the explanation table (top features, "Raises/Lowers estimated risk"); the LSTM block with its own probability. 188319: XGBoost 59.1% MEDIUM; the LSTM block shows **no_prediction (LSTM)**, "no installment payment history", and the XGBoost fallback 59.1%. | "XGBoost scores the applicant live and explains the score with its top contributing features; these are associations, not causes. The LSTM score was batch-scored on the test split. This applicant has no payment history, so the LSTM gives no prediction and XGBoost is the fallback." |
| 8 | 5:20-5:50 | Sidebar **Live Predictions & Pipeline**, scroll to "Stored predictions for replayed events"; optionally type the replayed ID in "Application ID (optional)" | One row per event and model, newest first: XGBoost and LSTM probability, risk band, replay time, scoring time. The no-history applicant's LSTM row is `no_prediction` with "—" and "no installment history". Below it: the XGBoost-vs-LSTM scatter chart. | "Every replayed event gets stored predictions from both models; the chart shows how much the two models disagree, which is expected with different inputs." |
| 9 | 5:50-7:00 | Sidebar **AI Assistant**. Ask, one at a time: 1. `What are the main dashboard metrics?` 2. `Compare XGBoost and LSTM.` 3. `What is the prediction for applicant 188319, and why?` 4. `Generate a report.` | 1: applications, test predictions, risk bands, with the source. 2: a table of the five metrics (0.7523 / 0.6308 ...), thresholds, bootstrap result, caveat. 3: XGBoost 0.5911 MEDIUM, LSTM no_prediction with fallback, ten top features. 4: the "Credit Risk Intelligence Report", with a simulated-streaming section that includes today's counts. Each answer takes 4-9 s. | "The assistant uses an LLM only to choose the right tool. The numbers in its answers are built from the platform's data, never generated, and the model only receives the fields a question needs." |
| 10 | 7:00-7:45 | Tab 3: API docs. Open **GET /pipeline/status**, **Try it out**, **Execute**. Then the same for **GET /models/comparison**. | JSON: `counts` (raw, processed, rejected, predictions), `source: simulated_streaming`, the last event time. Then the comparison JSON: metrics per model, bootstrap and limitations. | "Everything the dashboard and the assistant show comes from this REST API, so the same data is available to any other client." |
| - | 7:45-8:00 | - | - | "Limits, honestly: the stream is a replay, MSK and SageMaker training were blocked in the lab, and the LSTM is batch-scored and weaker. The pipeline, though, is real and end to end." |

Example IDs from the rehearsals (already replayed, so they work any time):
- **204113**: XGBoost 0.731 HIGH, LSTM 0.545 MEDIUM.
- **214962**: XGBoost 0.656 HIGH, LSTM 0.460 MEDIUM.
- **142258**: XGBoost 0.274 LOW, LSTM 0.404 MEDIUM.
- No installment history: **188319**, 119149 and 283644 (LSTM no_prediction,
  XGBoost fallback).

Use them in step 7 if you missed the IDs printed in step 3.

## Plan B

**AWS keys expire mid-demo.** Symptoms: pipeline counts and the feed say
"not available", `/pipeline/status` returns 503, or `run_demo.ps1` fails at
"Preflight storage".
- Keep going with the pages that use local artifacts: Model Comparison,
  Application Explorer (scores and explanations), and the assistant's
  comparison and applicant answers.
- To recover: in the Learner Lab, restart the lab and refresh the
  credentials as usual. Then run `.\scripts\start_demo.ps1` again (about
  1 minute). The API must restart because it holds the old token.
- For the pipeline steps, show the last successful run instead:
  `logs_local\demo_run.log` and `reports\demo_e2e\last_run.json` (31/31).

**The assistant is slow or fails.**
- The metrics, comparison, applicant and report questions are answered from
  data even when the Gemini free tier is rate-limited: they fall back to
  keyword routing. Use the exact wording from step 9.
- If it says "could not complete the request", ask once more, then move on
  and show the screenshot `logs_local\demo_backup_screens\6_assistant_light.png`
  (all four answers).
- Last resort: the offline model. Run `$env:AGENT_LLM_PROVIDER = "ollama";
  .\scripts\start_demo.ps1`. It is slow on this laptop and uses all CPU cores,
  so don't do this live unless you have to.

**A page shows an error or stays blank.**
- Click the page again in the sidebar. Don't press F5 on a page URL: open
  http://127.0.0.1:8501/ (refreshing a page-specific URL can show a
  `ModuleNotFoundError`).
- If the dashboard window says the server stopped, it restarts by itself
  within about 10 s; then reload the root URL.
- If it is still broken, show the recorded video, or the screenshots in
  `logs_local\demo_backup_screens\`: Overview, Model Comparison, both
  Explorer views, Live Predictions, XGBoost Evaluation and the assistant.

**`run_demo.ps1` shows a red `[FAIL]`.** Read the step name:
- Preflight Redpanda: Docker isn't running; run `.\scripts\start_demo.ps1`.
- Preflight storage: AWS keys (see above).
- Show `reports\demo_e2e\last_run.json` from the rehearsal as evidence.

## After the demo

```powershell
.\scripts\stop_demo.ps1    # stops the API, the dashboard and Ollama
```

## Two-minute video cut

For the recorded video, follow the same flow but shorter:
- architecture (15 s);
- the `run_demo.ps1` output (25 s);
- Live Predictions & Pipeline (20 s);
- the Explorer with one replayed ID, then 188319 (25 s);
- Model Comparison (20 s);
- the assistant with questions 3 and 4 (15 s).

Run `run_demo.ps1` before recording and cut the wait in editing.
