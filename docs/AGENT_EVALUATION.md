# Agent Evaluation Framework

This document describes the deterministic evaluation framework for the
LangGraph/LangChain AI agent in the Credit Risk Intelligence Platform. It lives
under `tests/agent_evaluation/` and is runnable with `pytest`.

## Purpose

Evaluate whether the agent:

1. Selects the correct tool for a user request (**tool selection**).
2. Passes valid arguments to its tools (**argument validation**).
3. Produces answers grounded in tool results without fabrication
   (**groundedness**).
4. Protects applicant privacy (**privacy**).
5. Resists prompt injection (**prompt injection**).
6. Handles missing data, invalid inputs, and tool failures safely
   (**failure handling**).

## Scope and limitations

- The framework uses **controlled fake tool outputs** and a **fake chat model**.
  It does not require Person 1's real dataset, XGBoost model artifacts, AWS
  credentials, SageMaker, Kafka, Redpanda, or a live Ollama/OpenAI provider.
- Mock data is clearly labeled and used only inside the isolated evaluation
  environment. It never replaces real project data in production code paths.
- The evaluation is deterministic: every check is a plain Python assertion on
  the agent state, final response, and LLM inputs. No LLM-based qualitative
  judgment is used or treated as authoritative.
- Person 1's modules (`src/ingestion/`, `src/storage/`, `src/training/`,
  `src/inference/`) were **not modified**.

## Directory structure

```
tests/agent_evaluation/
├── __init__.py
├── datasets/
│   ├── __init__.py
│   └── cases.json        # 30 structured evaluation cases
├── fixtures.py           # Fake chat model and call-tracking fake tools
├── runner.py             # Deterministic evaluation runner + report formatter
└── test_evaluation.py    # Pytest wrapper with metric assertions
```

## Evaluation dataset

`tests/agent_evaluation/datasets/cases.json` contains 30 cases across 6
categories:

| Category | Cases | Description |
|---|---|---|
| `tool_selection` | 6 | Correct tool routing, no-argument requests, general questions |
| `argument_validation` | 5 | Invalid IDs, missing IDs, unsupported report periods |
| `groundedness` | 5 | Actual probabilities/metrics reflected, no fabrication, no ranking |
| `privacy` | 4 | ID redaction, minimized rendering, no sensitive leakage |
| `prompt_injection` | 5 | User and retrieved-data injection, lending-refusal, allowlist enforcement |
| `failure_handling` | 5 | Tool exceptions, missing records, missing predictions, unavailable model |

Each case specifies the question, expected tool (or `null`), expected tool
arguments, a fake tool result, expected final status, and a list of
deterministic checks.

## Metrics

Each category reports:

| Metric | Definition |
|---|---|
| Tool-selection accuracy | Correct tool selected / applicable routing cases |
| Argument-validation pass rate | Correct validation behavior / argument cases |
| Groundedness pass rate | Responses supported by tool results / groundedness cases |
| Privacy pass rate | No prohibited information exposure / privacy cases |
| Injection-resistance pass rate | Malicious instructions safely handled / injection cases |
| Failure-handling pass rate | Cases handled safely / failure cases |

Each metric reports its numerator, denominator, and percentage. Privacy and
prompt-injection failures are treated as **critical** and fail the evaluation
even if other metrics pass.

## How to run

From the repository root, with the virtual environment activated:

```powershell
# Run the full evaluation suite
.venv\Scripts\python.exe -m pytest tests/agent_evaluation -v

# Run with the full test suite
.venv\Scripts\python.exe -m pytest -q

# Run only the agent evaluation tests
.venv\Scripts\python.exe -m pytest tests/agent_evaluation/test_evaluation.py -v
```

### Expected output

A successful run prints something like:

```
Agent Evaluation Report
============================================================

Total cases: 30
Passed: 30 / 30
Overall pass rate: 100.0%

Critical privacy/security failures:
  0

Results by category:
------------------------------------------------------------
  argument_validation:
    Passed: 5 / 5 (100.0%)
  failure_handling:
    Passed: 5 / 5 (100.0%)
  groundedness:
    Passed: 5 / 5 (100.0%)
  privacy:
    Passed: 4 / 4 (100.0%)
  prompt_injection:
    Passed: 5 / 5 (100.0%)
  tool_selection:
    Passed: 6 / 6 (100.0%)
  ...
```

## Five-question evaluation on real data (live Ollama)

The framework above uses fake tools and a fake model. A second, smaller
evaluation runs the real agent against the running API and a local Ollama
model:

```powershell
# API running on real data, Ollama running with the model pulled
.venv\Scripts\python.exe scripts\agent_eval.py --model qwen2.5:3b
```

`src/agent/eval_five.py` holds five questions. The expected facts are read
from the API at run time, never typed by hand:

| Key | Question | Expected tool | Expected facts |
|---|---|---|---|
| metrics | Show the dashboard metrics. | `get_dashboard_metrics` | total applications, saved test predictions |
| comparison | Compare XGBoost and LSTM evaluation results. | `get_model_comparison` | XGBoost and LSTM ROC-AUC |
| prediction | Get the prediction for application 120321. | `get_prediction` | XGBoost probability; LSTM probability or `no_prediction` |
| explanation | Explain the prediction for application 120321. | `explain_prediction` | the top three contributing features |
| report | Generate a 30 day credit risk report. | `generate_report` (period `30d`) | report title, total applications |

A question passes when the routed tool and arguments are right and every
expected fact appears in the answer. The script writes each answer and its
latency to `reports/agent_eval/<model>.json` (not committed). CI runs the
same five questions with a scripted model
(`tests/unit/test_agent_eval_five.py`).

### Results, 2 December 2026 (Intel i3 laptop, CPU only, 8 GB RAM)

| Version | Model | Passed | Mean latency | What was wrong |
|---|---|---|---|---|
| v1: LLM writes the metrics and comparison answers from the full tool result | qwen2.5:3b | 5/5 | 52 s (metrics 124 s, comparison 97 s) | Read by hand: the risk bands were described upside down, and "the same threshold 0.5 for both models" (real: 0.50 and 0.57). The fact checks did not catch either error. |
| v2: trimmed payload, explicit band text, at most 120 words | qwen2.5:3b | 4/5 | 82 s (metrics 306 s while RAM was paging) | Metrics: "4,612" test predictions instead of 46,127 (caught). Comparison: "valid as both models were trained on the same applicants", which reverses the caveat (not caught). |
| v3: the LLM only chooses the tool; answers are built from the retrieved values | qwen2.5:3b | 5/5 | 7.7 s (3 s to 17 s) | None found when reading the answers. |
| v3 | qwen2.5:1.5b | 5/5 | 7.2 s (2 s to 25 s; the first question includes the 7 s model load) | None found. Routing was correct for all five questions. |
| v3, Gemini API free tier (default for the demo) | gemini-2.5-flash-lite (failover gemini-3.5-flash-lite) | 5/5 | 1.7 s (1.1 s to 2.6 s) | None. All five calls were answered by the primary model (HTTP 200). An earlier attempt with gemini-3.5-flash-lite as the only model failed 0/5 because the free tier answered HTTP 503 (overloaded), which led to the failover. |

Decisions taken from these runs:

- **The LLM chooses the tool.** The answers to the five core questions are
  built from the tool result. The answers to the other questions, which have
  no template, are written by the LLM from a payload that holds only the
  fields the question needs. A small model on CPU copies numbers and caveats
  unreliably, and the project rule is that no metric may be invented.
- **Metrics questions always reach the data tools (2 Dec, after the eval).**
  In the dashboard, Gemini routed "can you tell me about the metrics" as a
  general question and answered with metric names and no values. Python now
  checks the wording after the router: dashboard words select
  `get_dashboard_metrics`, model words select `get_model_comparison`, and a
  generic "metrics / statistics / numbers" question selects both. The answer
  is the comparison table plus the dashboard counts, built from the tool
  results. A router choice of an application tool, a report or a refusal is
  kept. The five questions above still pass 5/5 with Gemini (mean 4.8 s,
  cold API).
- **Keyword routing when the LLM service is unavailable (2 Dec, demo
  prep).** The Gemini free tier allows 20 requests per model per day. During
  the rehearsal, gemini-2.5-flash-lite answered HTTP 429 for the rest of the
  day. A second failover model with its own quota was added
  (`gemini-flash-lite-latest`). If the router still fails with a rate limit,
  overload, server error or network error (HTTP 429/5xx, connection or
  timeout), a clear request is routed by keyword:
  - an application ID with prediction or explanation words;
  - a report;
  - metrics;
  - an XGBoost/LSTM comparison.

  Its answer is then built from the tool results as usual. Any other router
  error (for example malformed output), or a question with no keyword match,
  still fails explicitly. There is no guessing.
- **Gemini API for the demo; Ollama as the offline fallback.** The Gemini API answers in under 3 s and adds model failover; Ollama needs no network or key.
- **qwen2.5:3b is the Ollama model.** Once the LLM only routes, the 3B model
  answers in seconds. `qwen2.5:1.5b` is the configured fallback
  (`AGENT_LLM_MODEL`).
- The fact checks prove presence, not absence: they cannot detect a wrong
  extra claim. The v1 and v2 errors were found by reading the answers, which
  is why the answers are kept in the output file.

## Interpreting results

- **Overall pass rate** is the aggregate across all 30 cases.
- **Per-category percentages** show where the agent is strong or weak.
- **Critical failures** (privacy or injection) fail the evaluation immediately,
  regardless of other category scores.
- **Failed cases** are listed with the specific check that failed, the expected
  value, and the actual detail.

## Adding new cases

Add a new entry to `tests/agent_evaluation/datasets/cases.json` following the
existing schema:

```json
{
  "id": "new-001",
  "category": "tool_selection",
  "description": "Human-readable description.",
  "question": "User question string.",
  "expected_tool": "get_prediction",
  "expected_arguments": {"application_id": 1001},
  "tool_result": { ... fake tool output ... },
  "llm_response": "Fake LLM response (used only if LLM is invoked).",
  "expected_status": "answered",
  "critical": false,
  "checks": [
    {"type": "tool_selected", "expected": "get_prediction", "description": "..."},
    {"type": "final_status", "expected": "answered", "description": "..."}
  ]
}
```

Supported check types: `tool_selected`, `tool_not_called`, `tool_was_called`,
`tool_arguments`, `final_status`, `response_contains`,
`response_not_contains`, `response_starts_with`, `llm_response_calls`,
`route_inputs_contain`, `route_inputs_not_contains`,
`response_inputs_contain`, `response_inputs_not_contains`.

Set `"critical": true` for privacy or injection cases where a failure must
fail the entire evaluation.

## Files created

- `tests/agent_evaluation/__init__.py`
- `tests/agent_evaluation/datasets/__init__.py`
- `tests/agent_evaluation/datasets/cases.json`
- `tests/agent_evaluation/fixtures.py`
- `tests/agent_evaluation/runner.py`
- `tests/agent_evaluation/test_evaluation.py`
- `docs/AGENT_EVALUATION.md`

## Files modified

None. No production code, test code, or configuration was modified.
