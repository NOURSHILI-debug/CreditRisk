"""Five-question agent evaluation: questions, expected facts and checks.

Expected facts are read from the real project data (the API and the saved
artifacts it serves) independently of the agent, then looked for in the
agent's answer. The live runner is ``scripts/agent_eval.py`` (local Ollama);
CI runs the same questions with a mocked LLM
(``tests/unit/test_agent_eval_five.py``).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

DEMO_APPLICATION_ID = 120321


@dataclass(frozen=True)
class EvalQuestion:
    key: str
    question: str
    expected_tools: tuple[str, ...]
    expected_arguments: Mapping[str, Any]


QUESTIONS: tuple[EvalQuestion, ...] = (
    EvalQuestion(
        "metrics",
        "Show the dashboard metrics.",
        ("get_dashboard_metrics",),
        {},
    ),
    EvalQuestion(
        "comparison",
        "Compare XGBoost and LSTM evaluation results.",
        ("get_model_comparison",),
        {},
    ),
    EvalQuestion(
        "prediction",
        f"Get the prediction for application {DEMO_APPLICATION_ID}.",
        ("get_prediction",),
        {"application_id": DEMO_APPLICATION_ID},
    ),
    EvalQuestion(
        "explanation",
        f"Explain the prediction for application {DEMO_APPLICATION_ID}.",
        ("explain_prediction",),
        {"application_id": DEMO_APPLICATION_ID},
    ),
    EvalQuestion(
        "report",
        "Generate a 30 day credit risk report.",
        ("generate_report",),
        {"period": "30d"},
    ),
)


@dataclass(frozen=True)
class Fact:
    description: str
    variants: tuple[str, ...]

    def found_in(self, answer: str) -> bool:
        text = _normalize(answer)
        return any(_normalize(variant) in text for variant in self.variants)


def _normalize(text: str) -> str:
    # "307,511" and "307 511" both match "307511".
    return re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", text).lower()


def integer_fact(description: str, value: int) -> Fact:
    return Fact(description, (f"{value:,}", str(value)))


def probability_fact(description: str, value: float) -> Fact:
    """A probability/metric in [0, 1], accepted at 2-4 decimals or as a percent."""
    variants = {
        f"{value:.4f}",
        f"{value:.3f}",
        f"{value:.2f}",
        f"{value * 100:.1f}%",
        f"{value * 100:.2f}%",
        f"{value * 100:.1f} %",
    }
    return Fact(description, tuple(sorted(variants)))


def collect_sources(data_access: Any, application_id: int = DEMO_APPLICATION_ID) -> dict[str, Any]:
    """Read the real values the answers must contain (never from the agent)."""
    overview = data_access.get_overview_metrics()
    comparison = data_access.get_model_comparison()
    xgboost = data_access.get_model_prediction(application_id, "xgboost", include_explanation=True)
    lstm = data_access.get_model_prediction(application_id, "lstm", include_explanation=False)
    return {
        "overview": overview,
        "comparison": comparison,
        "xgboost": xgboost,
        "lstm": lstm,
    }


def expected_facts(sources: Mapping[str, Any]) -> dict[str, list[Fact]]:
    overview = sources["overview"]
    comparison = sources["comparison"]
    population = comparison["primary_population"]
    models = comparison["metrics"][population]["models"]
    xgboost = sources["xgboost"]
    lstm = sources["lstm"]
    top_features = (xgboost.get("explanation") or {}).get("top_features") or []

    prediction_facts = [probability_fact("XGBoost probability", float(xgboost["probability"]))]
    if lstm.get("status") == "available":
        prediction_facts.append(probability_fact("LSTM probability", float(lstm["probability"])))
    else:
        prediction_facts.append(Fact("LSTM no_prediction status", ("no_prediction",)))

    return {
        "metrics": [
            integer_fact("total applications", int(overview["total_applications"])),
            integer_fact("saved test predictions", int(overview["prediction_count"])),
        ],
        "comparison": [
            probability_fact(
                "XGBoost ROC-AUC", float(models["XGBoost"]["metrics"]["roc_auc"])
            ),
            probability_fact("LSTM ROC-AUC", float(models["LSTM"]["metrics"]["roc_auc"])),
        ],
        "prediction": prediction_facts,
        "explanation": [
            Fact(f"top feature {item['feature']}", (str(item["feature"]),))
            for item in top_features[:3]
        ],
        "report": [
            Fact("report title", ("Credit Risk Intelligence Report",)),
            integer_fact("total applications", int(overview["total_applications"])),
        ],
    }


@dataclass
class EvalResult:
    key: str
    question: str
    route_ok: bool
    selected_tools: list[str]
    tool_arguments: dict[str, Any]
    status: str
    latency_seconds: float
    facts_found: list[str] = field(default_factory=list)
    facts_missing: list[str] = field(default_factory=list)
    answer: str = ""

    @property
    def passed(self) -> bool:
        return self.route_ok and not self.facts_missing

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "question": self.question,
            "passed": self.passed,
            "route_ok": self.route_ok,
            "selected_tools": self.selected_tools,
            "tool_arguments": self.tool_arguments,
            "status": self.status,
            "latency_seconds": round(self.latency_seconds, 2),
            "facts_found": self.facts_found,
            "facts_missing": self.facts_missing,
            "answer": self.answer,
        }


def run_eval(
    run_agent: Callable[[str], Mapping[str, Any]],
    facts: Mapping[str, list[Fact]],
    questions: tuple[EvalQuestion, ...] = QUESTIONS,
) -> list[EvalResult]:
    results: list[EvalResult] = []
    for item in questions:
        started = time.perf_counter()
        state = run_agent(item.question)
        elapsed = time.perf_counter() - started
        answer = str(state.get("final_response") or "")
        selected = list(state.get("selected_tools") or [])
        arguments = dict(state.get("tool_arguments") or {})
        route_ok = tuple(selected) == item.expected_tools and all(
            arguments.get(name) == value for name, value in item.expected_arguments.items()
        )
        question_facts = facts.get(item.key, [])
        results.append(
            EvalResult(
                key=item.key,
                question=item.question,
                route_ok=route_ok,
                selected_tools=selected,
                tool_arguments=arguments,
                status=str(state.get("status")),
                latency_seconds=elapsed,
                facts_found=[fact.description for fact in question_facts if fact.found_in(answer)],
                facts_missing=[
                    fact.description for fact in question_facts if not fact.found_in(answer)
                ],
                answer=answer,
            )
        )
    return results
