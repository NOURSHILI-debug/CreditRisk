"""Five-question agent evaluation with a mocked LLM (CI version).

The live version (scripts/agent_eval.py) runs the same questions against the
API and local Ollama. Here the data sources return payloads shaped like the
real artifacts and the LLM is scripted, so the test checks routing, the
tool -> data -> answer path, and which fields the LLM is allowed to see.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from agent import eval_five
from agent.graph import run_agent
from dashboard import data_access

MARGIN = -0.033990975469350815
BASE = 0.11322737485170364
XGB_PROBABILITY = 1.0 / (1.0 + math.exp(-MARGIN))
TOP_FEATURES = [
    {"feature": "EXT_SOURCE_1", "shap_value": -0.3198, "effect": "decreases_risk"},
    {"feature": "DAYS_ID_PUBLISH", "shap_value": -0.3142, "effect": "decreases_risk"},
    {"feature": "AMT_GOODS_PRICE", "shap_value": 0.2750, "effect": "increases_risk"},
]
EXPLANATION = {
    "method": "tree_shap",
    "output_space": "log_odds",
    "base_value": BASE,
    "prediction_margin": MARGIN,
    "contribution_sum": MARGIN - BASE,
    "top_features": TOP_FEATURES,
}
OVERVIEW = {
    "total_applications": 307511,
    "prediction_count": 46127,
    "prediction_split": "test",
    "predicted_outcomes": {"0": 34967, "1": 11160},
    "risk_distribution": {"LOW": 23272, "MEDIUM": 15824, "HIGH": 7031},
    "risk_bands": {"low_upper": 0.3, "medium_upper": 0.6},
    "decision_threshold": 0.5,
    "source": "test_predictions.csv",
}
COMPARISON = {
    "status": "available",
    "generated_at": "2026-11-30T06:11:01Z",
    "primary_population": "history_only",
    "split_protocol": {"random_state": 42, "ratios": {"train": 0.7, "validation": 0.15, "test": 0.15}},
    "models": {
        "XGBoost": {"model_version": "baseline-v2-local", "model_hash": "abc"},
        "LSTM": {"model_version": "local-v1", "model_hash": "def"},
    },
    "metrics": {
        "history_only": {
            "population": {"n_samples": 43697},
            "models": {
                "XGBoost": {
                    "threshold": 0.5,
                    "metrics": {"roc_auc": 0.7523, "pr_auc": 0.2363, "precision": 0.1926, "recall": 0.5820, "f1": 0.2894},
                },
                "LSTM": {
                    "threshold": 0.57,
                    "metrics": {"roc_auc": 0.6308, "pr_auc": 0.1490, "precision": 0.1552, "recall": 0.3113, "f1": 0.2072},
                },
            },
        }
    },
    "bootstrap": {"method": "paired percentile bootstrap", "n_resamples": 1000},
    "bootstrap_wins": {"XGBoost": 8, "LSTM": 0, "total": 8, "all_significant": True},
    "limitations": ["XGBoost uses application-form features; LSTM uses installment payment sequences."],
}
LSTM = {
    "status": "available",
    "model_name": "LSTM",
    "model_version": "local-v1",
    "probability": 0.4434,
    "risk_level": "MEDIUM",
    "reason": None,
    "source": "batch_scores:test_split",
}


def _recent(minutes: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


FEED = {
    "status": "available",
    "items": [
        {"event_id": "e1", "application_id": 120321, "model_name": "XGBoost", "status": "available",
         "default_risk_probability": XGB_PROBABILITY, "risk_level": "MEDIUM", "prediction_timestamp": _recent(5)},
        {"event_id": "e1", "application_id": 120321, "model_name": "LSTM", "status": "available",
         "default_risk_probability": 0.4434, "risk_level": "MEDIUM", "prediction_timestamp": _recent(5)},
        {"event_id": "e2", "application_id": 121452, "model_name": "LSTM", "status": "no_prediction",
         "default_risk_probability": None, "reason": "no_installment_history",
         "prediction_timestamp": (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()},
    ],
}


@pytest.fixture()
def artifact_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    def credit_risk_prediction(application_id: int, *, include_explanation: bool):
        assert application_id == eval_five.DEMO_APPLICATION_ID
        return data_access.CreditRiskPrediction(
            status="available",
            probability=XGB_PROBABILITY,
            risk_level="MEDIUM",
            model_name="XGBoost",
            model_version="baseline-v2-local",
            prediction_timestamp="2026-12-02T10:00:00Z",
            explanation=EXPLANATION if include_explanation else None,
        )

    def model_prediction(application_id: int, model: str, *, include_explanation: bool = True):
        assert application_id == eval_five.DEMO_APPLICATION_ID
        if model == "lstm":
            return dict(LSTM)
        return {"status": "available", "probability": XGB_PROBABILITY, "explanation": EXPLANATION}

    monkeypatch.setattr(data_access, "get_credit_risk_prediction", credit_risk_prediction)
    monkeypatch.setattr(data_access, "get_model_prediction", model_prediction)
    monkeypatch.setattr(data_access, "get_overview_metrics", lambda *a, **k: dict(OVERVIEW))
    monkeypatch.setattr(data_access, "get_model_comparison", lambda: json.loads(json.dumps(COMPARISON)))
    monkeypatch.setattr(
        data_access, "get_applications_page", lambda **_k: (pd.DataFrame(), 307511)
    )
    monkeypatch.setattr(
        data_access,
        "get_prediction_summary",
        lambda *a, **k: {
            "prediction_count": 46127,
            "risk_distribution": OVERVIEW["risk_distribution"],
            "predicted_outcomes": OVERVIEW["predicted_outcomes"],
            "source": "test_predictions.csv",
            "split": "test",
        },
    )
    monkeypatch.setattr(
        data_access,
        "get_pipeline_status",
        lambda: data_access.PipelineStatusSnapshot(
            status="available", raw_count=51, processed_count=49, rejected_count=6,
            error_count=6, predictions_count=49, last_event_timestamp="2026-11-11T10:15:45Z",
        ),
    )
    monkeypatch.setattr(data_access, "get_stored_predictions", lambda *a, **k: FEED)
    monkeypatch.setattr(data_access, "is_mock_mode", lambda: False)


class ScriptedRouter:
    ROUTES = (
        ("dashboard metrics", "get_dashboard_metrics"),
        ("compare", "get_model_comparison"),
        ("explain", "explain_prediction"),
        ("get the prediction", "get_prediction"),
        ("report", "generate_report"),
    )

    def __init__(self, owner: "ScriptedLLM") -> None:
        self.owner = owner

    def invoke(self, messages: list[Any]) -> dict[str, Any]:
        question = str(messages[-1].content).lower()
        self.owner.routed.append(question)
        for keyword, tool in self.ROUTES:
            if keyword in question:
                return {"tools": [tool]}
        return {"tool": "general"}


class ScriptedLLM:
    """Routes by keyword; answers by restating the evidence it was given."""

    def __init__(self) -> None:
        self.routed: list[str] = []
        self.evidence: list[dict[str, Any]] = []

    def with_structured_output(self, _schema: Any, **_kwargs: Any) -> ScriptedRouter:
        return ScriptedRouter(self)

    def invoke(self, messages: list[Any]) -> dict[str, str]:
        payload = json.loads(messages[-1].content)
        self.evidence.append(payload)
        return {"content": "From the retrieved data: " + json.dumps(payload["tool_result"])}


def test_five_question_eval_passes_with_mocked_llm(artifact_sources: None) -> None:
    llm = ScriptedLLM()
    facts = eval_five.expected_facts(eval_five.collect_sources(data_access))

    results = eval_five.run_eval(lambda question: run_agent(question, model=llm), facts)

    failures = {r.key: (r.selected_tools, r.facts_missing, r.answer[:300]) for r in results if not r.passed}
    assert not failures
    assert [r.key for r in results] == ["metrics", "comparison", "prediction", "explanation", "report"]
    # The LLM only routes: every answer of the five is rendered from the
    # retrieved values (a 3B model mis-copied numbers in the live run).
    assert llm.evidence == []
    assert len(llm.routed) == 5
    assert all("120321" not in question for question in llm.routed)


def test_comparison_answer_is_rendered_from_the_artifact(artifact_sources: None) -> None:
    llm = ScriptedLLM()
    state = run_agent("Compare XGBoost and LSTM evaluation results.", model=llm)

    answer = state["final_response"]
    assert llm.evidence == []
    assert "same 43,697 held-out test applicants" in answer
    assert "| ROC-AUC | 0.7523 | 0.6308 |" in answer
    assert "Decision thresholds: XGBoost 0.50, LSTM 0.57." in answer
    assert "XGBoost better on 8 of 8 metrics, LSTM on 0." in answer
    assert "does not show which model type is better" in answer
    assert "model_hash" not in answer


def test_metrics_answer_is_rendered_with_correct_bands(artifact_sources: None) -> None:
    llm = ScriptedLLM()
    state = run_agent("Show the dashboard metrics.", model=llm)

    answer = state["final_response"]
    assert llm.evidence == []
    assert "Applications in the dataset: 307,511" in answer
    assert "LOW 23,272 (below 0.30)" in answer
    assert "HIGH 7,031 (0.60 or more)" in answer


METRICS_TABLE_ROWS = (
    "| ROC-AUC | 0.7523 | 0.6308 |",
    "| PR-AUC | 0.2363 | 0.1490 |",
    "| Precision | 0.1926 | 0.1552 |",
    "| Recall | 0.5820 | 0.3113 |",
    "| F1-score | 0.2894 | 0.2072 |",
)


@pytest.mark.parametrize(
    "question",
    [
        "can you tell me about the metrics",
        "Can you tell me about the metrics?",
        "What are the key statistics?",
        "tell me the numbers",
    ],
)
def test_generic_metrics_question_answers_with_real_numbers(
    artifact_sources: None, question: str
) -> None:
    # The scripted router answers "general" here, as Gemini did in the live
    # bug; the Python guard must still route to both data tools.
    llm = ScriptedLLM()
    state = run_agent(question, model=llm)

    answer = state["final_response"]
    assert state["selected_tools"] == ["get_model_comparison", "get_dashboard_metrics"]
    assert state["status"] == "answered"
    assert llm.evidence == []  # numbers come from the artifacts, not the LLM
    for row in METRICS_TABLE_ROWS:
        assert row in answer
    assert "same 43,697 held-out test applicants" in answer
    assert "Applications in the dataset: 307,511" in answer
    assert "XGBoost predictions on the test split: 46,127" in answer
    assert "LOW 23,272 (below 0.30)" in answer
    assert "XGBoost better on 8 of 8 metrics, LSTM on 0." in answer
    assert "does not show which model type is better" in answer


def test_router_that_picks_only_dashboard_metrics_gets_the_comparison_too(
    artifact_sources: None,
) -> None:
    class DashboardOnlyLLM(ScriptedLLM):
        def with_structured_output(self, _schema: Any, **_kwargs: Any) -> Any:
            class Router:
                def invoke(self, _messages: list[Any]) -> dict[str, Any]:
                    return {"tools": ["get_dashboard_metrics"]}

            return Router()

    state = run_agent("can you tell me about the metrics", model=DashboardOnlyLLM())

    assert state["selected_tools"] == ["get_model_comparison", "get_dashboard_metrics"]
    assert "| ROC-AUC | 0.7523 | 0.6308 |" in state["final_response"]


def test_one_missing_source_is_reported_not_invented(
    artifact_sources: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent import graph

    monkeypatch.setitem(
        graph._ALLOWED_TOOLS,
        "get_model_comparison",
        lambda: {"status": "unavailable", "message": "Comparison artifact missing."},
    )

    state = run_agent("can you tell me about the metrics", model=ScriptedLLM())

    answer = state["final_response"]
    assert state["status"] == "partial"
    assert "The model comparison is not available right now." in answer
    assert "0.7523" not in answer
    assert "Applications in the dataset: 307,511" in answer


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("can you tell me about the metrics", ["get_model_comparison", "get_dashboard_metrics"]),
        ("Show dashboard metrics.", ["get_dashboard_metrics"]),
        ("How many applications are in the risk bands? Show the stats.", ["get_dashboard_metrics"]),
        ("What are the model metrics?", ["get_model_comparison"]),
        ("What is the ROC-AUC of the LSTM?", ["get_model_comparison"]),
        ("What does TARGET=1 mean?", []),
        ("Explain the metrics for application 120321.", []),
        ("Generate a metrics report for 30 days.", []),
    ],
)
def test_platform_metrics_keyword_routes(question: str, expected: list[str]) -> None:
    from agent.graph import _platform_metrics_tools

    assert _platform_metrics_tools(question) == expected


def test_router_choice_of_an_application_tool_is_kept() -> None:
    from agent.graph import RouteDecision, _ground_metrics_decision

    decision = RouteDecision(tools=["explain_prediction"])
    assert _ground_metrics_decision(decision, "explain these numbers") is decision
    refused = RouteDecision(tool="unsupported")
    assert _ground_metrics_decision(refused, "show the metrics") is refused


def test_llm_evidence_for_other_tools_is_unchanged() -> None:
    from agent.graph import _llm_evidence

    state = {"selected_tools": ["get_application_details"]}
    payload = {"status": "available", "application": {"AMT_CREDIT": 1.0}}
    assert _llm_evidence(state, payload) is payload


def test_prediction_answer_shows_both_models_without_llm(artifact_sources: None) -> None:
    llm = ScriptedLLM()
    state = run_agent("Get the prediction for application 120321.", model=llm)

    answer = state["final_response"]
    assert f"{XGB_PROBABILITY:.4f}" in answer
    assert "LSTM (local-v1): 0.4434" in answer
    assert "120321" not in answer
    assert llm.evidence == []


def test_applicant_answer_has_no_raw_json_and_keeps_the_explanation(
    artifact_sources: None,
) -> None:
    class BothToolsLLM(ScriptedLLM):
        def with_structured_output(self, _schema: Any, **_kwargs: Any) -> Any:
            class Router:
                def invoke(self, _messages: list[Any]) -> dict[str, Any]:
                    return {"tools": ["get_prediction", "explain_prediction"]}

            return Router()

    state = run_agent(
        "What is the prediction for applicant 120321, and why?", model=BothToolsLLM()
    )

    answer = state["final_response"]
    assert "Retrieved data" not in answer
    assert "{" not in answer  # no JSON dump in the chat answer
    assert f"{XGB_PROBABILITY:.4f}" in answer
    assert "LSTM (local-v1): 0.4434" in answer
    assert "\n\nTop contributing features" in answer  # own paragraph in markdown
    assert "- EXT_SOURCE_1: -0.3198 (decreases risk)" in answer
    assert "120321" not in answer


def _rate_limited() -> Exception:
    import httpx
    import openai

    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    return openai.RateLimitError(
        "free tier quota exceeded", response=httpx.Response(429, request=request), body=None
    )


class UnavailableRouterLLM(ScriptedLLM):
    """The router service is down (e.g. Gemini daily quota used up)."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def with_structured_output(self, _schema: Any, **_kwargs: Any) -> Any:
        error = self.error

        class Router:
            def invoke(self, _messages: list[Any]) -> dict[str, Any]:
                raise error

        return Router()


@pytest.mark.parametrize(
    ("question", "tools", "expected"),
    [
        ("What are the main dashboard metrics?", ["get_dashboard_metrics"],
         "Applications in the dataset: 307,511"),
        ("Compare XGBoost and LSTM.", ["get_model_comparison"],
         "| ROC-AUC | 0.7523 | 0.6308 |"),
        ("What is the prediction for applicant 120321, and why?",
         ["get_prediction", "explain_prediction"], "LSTM (local-v1): 0.4434"),
        ("Generate a report.", ["generate_report"], "Credit Risk Intelligence Report"),
    ],
)
def test_demo_questions_are_answered_when_the_llm_is_rate_limited(
    artifact_sources: None, question: str, tools: list[str], expected: str
) -> None:
    llm = UnavailableRouterLLM(_rate_limited())

    state = run_agent(question, model=llm)

    assert state["selected_tools"] == tools
    assert state["status"] in {"answered", "success"}
    assert expected in state["final_response"]
    assert llm.evidence == []


def test_unclear_question_still_fails_explicitly_when_the_llm_is_rate_limited(
    artifact_sources: None,
) -> None:
    state = run_agent("What does TARGET=1 mean?", model=UnavailableRouterLLM(_rate_limited()))

    assert state["status"] == "error"
    assert state["error"] == "routing_failed:RateLimitError"


def test_other_router_errors_get_no_keyword_fallback(artifact_sources: None) -> None:
    state = run_agent(
        "What are the main dashboard metrics?",
        model=UnavailableRouterLLM(RuntimeError("unexpected")),
    )

    assert state["status"] == "error"
    assert state["error"] == "routing_failed:RuntimeError"


def test_report_applies_period_to_stored_predictions_only(artifact_sources: None) -> None:
    state = run_agent("Generate a 30 day credit risk report.", model=ScriptedLLM())

    report = state["tool_result"]
    streaming = report["simulated_streaming"]
    assert streaming["pipeline_counts"]["stored_predictions"] == 49
    # The 60-day-old record is outside the 30-day window.
    assert streaming["stored_predictions"]["records_in_period"] == 2
    assert streaming["stored_predictions"]["lstm_scored"] == 1
    coverage = report["metadata"]["period_coverage"]["sections"]["simulated_streaming"]
    assert coverage["status"] == "applied"
    assert "Simulated streaming (historical replay)" in state["final_response"]
    assert "ROC-AUC 0.7523" in state["final_response"]
