from __future__ import annotations

import json
import ipaddress
import logging
import math
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent import prompts, tools
from agent.privacy import (
    minimize_application_lookup,
    redact_applicant_identifier_fields,
    redact_application_ids,
)
from agent.state import AgentConversationContext, AgentMessage, AgentState, AgentTool

logger = logging.getLogger(__name__)

_APP_ID_PATTERN = re.compile(
    r"\b(?:application|app|applicant)"
    r"(?:\s+(?:details?|information|record|data))?"
    r"(?:\s+(?:is|for))?"
    r"(?:\s+id)?\s*(?:number\s*|no\.?\s*)?[:#]?\s*"
    r"([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?!\w|\.\d)",
    re.IGNORECASE,
)
_CONTEXT_REFERENCE_PATTERN = re.compile(
    r"\b(?:this|that|same|it|previous|last|former|why)\b",
    re.IGNORECASE,
)
_DECISION_REQUEST_PATTERN = re.compile(
    r"\b(?:approve|approving|reject|rejecting|decline|declining|accept|accepting)\b"
    r".*\b(?:application|loan|credit)\b"
    r"|\b(?:loan|credit)\s+(?:approval|rejection|decision)\b"
    r"|\b(?:should|can|may)\s+i\s+(?:lend|approve|reject)\b"
    r"|\b(?:application|loan|credit)\b.*\b(?:eligib(?:le|ility)|approve|reject)\b",
    re.IGNORECASE,
)
# Questions about "the metrics" / statistics / performance must be answered
# from the artifacts. A router LLM sometimes treated "can you tell me about
# the metrics" as a conceptual question and listed metric names with no
# values, so Python guarantees the data tools for this phrasing.
_METRICS_QUESTION_PATTERN = re.compile(
    r"\b(?:metrics?|statistics?|stats|kpis?|numbers|figures|performance|"
    r"roc[- ]?auc|pr[- ]?auc|auc|precision|recall|f1(?:[- ]score)?)\b",
    re.IGNORECASE,
)
_DASHBOARD_HINT_PATTERN = re.compile(
    r"\b(?:dashboard|portfolio|overview|applications?|predictions?|counts?|"
    r"how\s+many|risk\s+(?:bands?|distribution|levels?))\b",
    re.IGNORECASE,
)
_MODEL_HINT_PATTERN = re.compile(
    r"\b(?:models?|xgboost|lstm|compar(?:e|ison|ing)|versus|vs\.?|evaluation|"
    r"performance|roc[- ]?auc|pr[- ]?auc|auc|precision|recall|f1(?:[- ]score)?)\b",
    re.IGNORECASE,
)
_PLATFORM_METRICS_TOOLS = {"get_dashboard_metrics", "get_model_comparison"}
_ALLOWED_TOOLS: dict[AgentTool, Callable[..., dict[str, Any]]] = {
    "get_application_details": tools.get_application_details,
    "get_dashboard_metrics": tools.get_dashboard_metrics,
    "get_model_comparison": tools.get_model_comparison,
    "get_prediction": tools.get_prediction,
    "explain_prediction": tools.explain_prediction,
    "generate_report": tools.generate_report,
}
_APPLICATION_TOOLS = {
    "get_application_details",
    "get_prediction",
    "explain_prediction",
}
_ROUTABLE_TOOLS = Literal[
    "get_application_details",
    "get_dashboard_metrics",
    "get_model_comparison",
    "get_prediction",
    "explain_prediction",
    "generate_report",
    "general",
    "unsupported",
]


class AgentConfigurationError(RuntimeError):
    """Raised when an LLM request cannot be configured."""


class RouteDecision(BaseModel):
    """Structured intent decision; tool arguments are always extracted in Python."""

    model_config = ConfigDict(extra="forbid")

    tool: _ROUTABLE_TOOLS | None = None
    tools: list[AgentTool] = Field(default_factory=list)
    needs_clarification: bool = False

    @model_validator(mode="after")
    def validate_route(self) -> "RouteDecision":
        if self.tools and self.tool is not None:
            if self.tool == "general":
                # Some local models emit the legacy general marker alongside
                # an explicit allowlisted tool list. The tool list is the more
                # specific structured intent, so discard only that redundant
                # marker before normal graph dispatch.
                self.tool = None
            elif self.tools == [self.tool]:
                # Some structured-output models repeat a single selection in
                # both schema fields. Collapse only an exact duplicate; any
                # additional selection remains a validation error.
                self.tools = []
            elif self.tool == "unsupported":
                raise ValueError("Unsupported routes cannot select tools.")
            else:
                raise ValueError("Choose either one legacy tool or a tools list.")
        return self


# Local Ollama is the default: no API key, no paid calls. OpenAI stays
# selectable through AGENT_LLM_PROVIDER=openai but is never the default.
DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
FALLBACK_OLLAMA_MODEL = "qwen2.5:1.5b"
OLLAMA_CONTEXT_TOKENS = 4096
OLLAMA_MAX_ANSWER_TOKENS = 320
OLLAMA_KEEP_ALIVE = "30m"


# Gemini API (free tier) through its OpenAI-compatible endpoint.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Chosen from the key's model list (2 Dec 2026): Flash-Lite models with
# function calling, about 1 s per routing call. The 3.x Flash-Lite models were
# intermittently overloaded (HTTP 503) on the free tier, so the primary is
# gemini-2.5-flash-lite and any failure moves on to the next model.
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
# Each model has its own free-tier quota (20 requests per day): more
# fallbacks = more requests per day. Checked 2 Dec 2026.
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-flash-lite-latest")
DEFAULT_GEMINI_REASONING_EFFORT = "minimal"
GEMINI_TIMEOUT_SECONDS = 60
_PROJECT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def _dotenv_value(name: str, path: Path | None = None) -> str:
    """Return one variable from the project's .env file ("" if absent).

    Only the requested name is read; values are never logged.
    """
    try:
        lines = (path or _PROJECT_ENV_FILE).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        if not separator or key.strip() != name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1]
        return value.split(" #", 1)[0].strip()
    return ""


def gemini_api_key() -> str:
    """GEMINI_API_KEY from the environment, else from the project's .env."""
    return (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or _dotenv_value("GEMINI_API_KEY").strip()
    )


def _provider() -> str:
    return os.environ.get("AGENT_LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()


def _gemini_fallback_models(primary: str) -> list[str]:
    configured = os.environ.get("GEMINI_FALLBACK_MODELS")
    names = (
        [name.strip() for name in configured.split(",")]
        if configured is not None
        else list(DEFAULT_GEMINI_FALLBACK_MODELS)
    )
    return [name for name in names if name and name != primary]


def _create_gemini_model() -> Any:
    """Gemini through its OpenAI-compatible endpoint, with model failover."""
    api_key = gemini_api_key()
    if not api_key:
        raise AgentConfigurationError(
            "GEMINI_API_KEY is required for AGENT_LLM_PROVIDER=gemini. Set it in the "
            "environment or in the project's .env file."
        )
    from langchain_openai import ChatOpenAI

    model_name = os.environ.get("AGENT_LLM_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not model_name:
        raise AgentConfigurationError("AGENT_LLM_MODEL must not be empty.")
    base_url = (
        os.environ.get("GEMINI_BASE_URL", GEMINI_BASE_URL).strip() or GEMINI_BASE_URL
    )
    effort = os.environ.get(
        "GEMINI_REASONING_EFFORT", DEFAULT_GEMINI_REASONING_EFFORT
    ).strip().lower()

    def chat(name: str) -> Any:
        options: dict[str, Any] = {
            "model": name,
            # The Gemini key is passed as the OpenAI client's API key.
            "api_key": api_key,
            "base_url": base_url,
            "temperature": 0,
            "timeout": GEMINI_TIMEOUT_SECONDS,
            # One retry, then the next model: overload (503) should not stall.
            "max_retries": 1,
        }
        if effort:
            options["reasoning_effort"] = effort
        return ChatOpenAI(**options)

    primary = chat(model_name)
    fallbacks = [chat(name) for name in _gemini_fallback_models(model_name)]
    # with_fallbacks keeps with_structured_output/invoke working on every model.
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def _create_chat_model() -> BaseChatModel:
    provider = _provider()
    if provider == "gemini":
        return _create_gemini_model()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model_name = os.environ.get("AGENT_LLM_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        if not model_name:
            raise AgentConfigurationError("AGENT_LLM_MODEL must not be empty.")
        base_url = _validated_ollama_base_url(
            os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            allow_remote=os.environ.get("OLLAMA_ALLOW_REMOTE", "false"),
        )
        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
            # The prompts exceed Ollama's small default context; truncation
            # would silently drop the evidence.
            num_ctx=OLLAMA_CONTEXT_TOKENS,
            # CPU-only demo machine (~9 tokens/s): cap the answer length.
            num_predict=OLLAMA_MAX_ANSWER_TOKENS,
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
    if provider != "openai":
        raise AgentConfigurationError(
            f"Unsupported agent LLM provider {provider!r}; supported providers: "
            "'gemini', 'ollama', 'openai'."
        )
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise AgentConfigurationError(
            "OPENAI_API_KEY is required to run the agent. Set it in the environment "
            "or inject a chat model when building the graph."
        )

    from langchain_openai import ChatOpenAI

    model_name = os.environ.get("AGENT_LLM_MODEL", "gpt-4o-mini").strip()
    if not model_name:
        raise AgentConfigurationError("AGENT_LLM_MODEL must not be empty.")
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    options: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": 0,
    }
    if base_url:
        options["base_url"] = base_url
    return ChatOpenAI(**options)


def _validated_ollama_base_url(value: str, *, allow_remote: str = "false") -> str:
    """Validate a local Ollama endpoint or explicitly approved HTTPS endpoint."""
    if allow_remote.strip().casefold() not in {"true", "false"}:
        raise AgentConfigurationError("OLLAMA_ALLOW_REMOTE must be 'true' or 'false'.")
    remote_enabled = allow_remote.strip().casefold() == "true"
    if not isinstance(value, str) or not value or value != value.strip():
        raise AgentConfigurationError("OLLAMA_BASE_URL must be a valid absolute URL.")
    if any(character.isspace() for character in value):
        raise AgentConfigurationError("OLLAMA_BASE_URL must be a valid absolute URL.")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise AgentConfigurationError("OLLAMA_BASE_URL must be a valid absolute URL.") from error
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or not parsed.netloc
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
        or parsed.netloc.endswith(":")
    ):
        raise AgentConfigurationError("OLLAMA_BASE_URL must be a valid absolute URL.")
    try:
        address = ipaddress.ip_address(hostname)
        is_local = address.is_loopback and "%" not in hostname
    except ValueError:
        is_local = hostname.casefold() == "localhost"
        if not is_local:
            try:
                ascii_hostname = hostname.encode("idna").decode("ascii")
            except UnicodeError as error:
                raise AgentConfigurationError(
                    "OLLAMA_BASE_URL must contain a valid hostname."
                ) from error
            labels = ascii_hostname.split(".")
            if len(ascii_hostname) > 253 or any(
                not label
                or len(label) > 63
                or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label)
                is None
                for label in labels
            ):
                raise AgentConfigurationError(
                    "OLLAMA_BASE_URL must contain a valid hostname."
                )
    if is_local:
        return value.rstrip("/")
    if not remote_enabled:
        raise AgentConfigurationError(
            "Remote Ollama endpoints require OLLAMA_ALLOW_REMOTE=true."
        )
    if parsed.scheme.casefold() != "https":
        raise AgentConfigurationError(
            "Remote Ollama endpoints must use HTTPS when explicitly enabled."
        )
    return value.rstrip("/")


def _extract_application_id(question: str) -> tuple[int | None, str | None]:
    matches = [match.group(1) for match in _APP_ID_PATTERN.finditer(question)]
    if not matches:
        return None, None
    if len(matches) != 1:
        return None, "Provide exactly one application ID."

    raw_id = matches[0]
    if not raw_id.isascii() or not raw_id.isdigit():
        return None, "Application ID must be a positive integer."
    try:
        application_id = int(raw_id)
    except ValueError:
        return None, "Application ID must be a positive integer."
    if application_id <= 0:
        return None, "Application ID must be a positive integer."
    return application_id, None


def _platform_metrics_tools(question: str) -> list[AgentTool]:
    """Data tools a platform-metrics question needs ([] if it is not one).

    Dashboard wording -> dashboard metrics; model wording -> the XGBoost vs
    LSTM comparison; generic wording ("tell me about the metrics") -> both.
    Questions about one application or a report are left to the router.
    """
    if not _METRICS_QUESTION_PATTERN.search(question):
        return []
    if _APP_ID_PATTERN.search(question) or re.search(r"\breports?\b", question, re.I):
        return []
    dashboard = bool(_DASHBOARD_HINT_PATTERN.search(question))
    model = bool(_MODEL_HINT_PATTERN.search(question))
    if dashboard and not model:
        return ["get_dashboard_metrics"]
    if model and not dashboard:
        return ["get_model_comparison"]
    return ["get_model_comparison", "get_dashboard_metrics"]


_REPORT_REQUEST_PATTERN = re.compile(r"\breports?\b", re.IGNORECASE)
_PREDICTION_WORDS_PATTERN = re.compile(
    r"\b(?:predict\w*|scores?|probabilit\w*|risk)\b", re.IGNORECASE
)
_EXPLANATION_WORDS_PATTERN = re.compile(
    r"\b(?:why|explain\w*|explanation|reasons?|shap|features?|contribut\w*)\b",
    re.IGNORECASE,
)
_COMPARE_WORDS_PATTERN = re.compile(r"\b(?:compar\w*|versus|vs\.?)\b", re.IGNORECASE)


def _provider_unavailable(error: Exception) -> bool:
    """True when the LLM service is down or rate-limited (not a wrong answer).

    The Gemini free tier allows 20 requests per model per day; a 429 or 503
    then reaches the router. Malformed router output is not included: it
    must keep failing explicitly.
    """
    try:
        import openai

        if isinstance(error, openai.APIConnectionError):  # includes timeouts
            return True
        if isinstance(error, openai.APIStatusError) and error.status_code in {
            429, 500, 502, 503, 504,
        }:
            return True
    except ImportError:  # pragma: no cover - openai is a runtime dependency
        pass
    try:
        import httpx

        if isinstance(error, httpx.TransportError):
            return True
    except ImportError:  # pragma: no cover
        pass
    return False


def _keyword_route(question: str) -> RouteDecision | None:
    """Route a clear request without the LLM (used when the LLM is unavailable).

    Covers reports, a prediction/explanation for one application ID, the
    model comparison and platform metrics. Anything else returns None.
    """
    has_application = bool(_APP_ID_PATTERN.search(question))
    if has_application:
        tools: list[AgentTool] = []
        if _PREDICTION_WORDS_PATTERN.search(question):
            tools.append("get_prediction")
        if _EXPLANATION_WORDS_PATTERN.search(question):
            tools.append("explain_prediction")
        return RouteDecision(tools=tools) if tools else None
    if _REPORT_REQUEST_PATTERN.search(question):
        return RouteDecision(tools=["generate_report"])
    metrics_tools = _platform_metrics_tools(question)
    if metrics_tools:
        return RouteDecision(tools=metrics_tools)
    if _COMPARE_WORDS_PATTERN.search(question) and _MODEL_HINT_PATTERN.search(question):
        return RouteDecision(tools=["get_model_comparison"])
    return None


def _ground_metrics_decision(
    decision: RouteDecision,
    question: str,
    *,
    current_application_id: int | None = None,
) -> RouteDecision:
    """Make sure a metrics question reaches the data tools.

    The router's choice is kept when it selected something more specific
    (an application tool, a report) or refused the request.
    """
    keyword_tools = _platform_metrics_tools(question)
    if not keyword_tools or decision.tool == "unsupported":
        return decision
    # Never re-add a tool that is not on the allowlist.
    if any(tool_name not in _ALLOWED_TOOLS for tool_name in keyword_tools):
        return decision
    if current_application_id is not None and _CONTEXT_REFERENCE_PATTERN.search(question):
        return decision
    chosen: list[str] = list(decision.tools) or (
        [decision.tool] if decision.tool not in {None, "general"} else []
    )
    if any(tool_name not in _PLATFORM_METRICS_TOOLS for tool_name in chosen):
        return decision
    combined = set(keyword_tools) | set(chosen)
    if chosen and set(chosen) == combined and not decision.needs_clarification:
        return decision
    logger.info(
        "Metrics question grounded on data tools (router chose %s).",
        "+".join(chosen) or decision.tool or "no tool",
    )
    return RouteDecision(tools=sorted(combined))


def _decision_from_model(
    model: BaseChatModel,
    question: str,
    *,
    current_application_id: int | None = None,
    last_intent: str | None = None,
) -> RouteDecision:
    explicit_provider = os.environ.get("AGENT_LLM_PROVIDER", "").strip().lower()
    if (
        type(model).__module__.startswith("langchain_ollama")
        or explicit_provider == "ollama"
    ):
        # Ollama's JSON-schema structured output is separate from function
        # calling. The graph executes its own Python allowlist after routing.
        router = model.with_structured_output(
            RouteDecision, method="json_schema"
        )
    elif explicit_provider == "gemini":
        # Gemini's OpenAI-compatible endpoint: route with function calling.
        router = model.with_structured_output(
            RouteDecision, method="function_calling"
        )
    else:
        router = model.with_structured_output(RouteDecision)
    messages = [
        SystemMessage(
            content=prompts.ROUTER_SYSTEM_PROMPT.format(
                platform_facts=prompts.PLATFORM_FACTS
            )
        )
    ]
    if current_application_id is not None:
        messages.append(
            SystemMessage(
                content=(
                    "Session context only: an application is available for a clear "
                    "follow-up; previous intent was "
                    f"{last_intent or 'not recorded'}. Do not assume or repeat its ID. "
                    "Previous tool outputs are not fresh evidence; retrieve again."
                )
            )
        )
    messages.append(HumanMessage(content=redact_application_ids(question)))
    decision = router.invoke(messages)
    if isinstance(decision, RouteDecision):
        return decision
    if isinstance(decision, Mapping):
        return RouteDecision.model_validate(decision)
    raise ValueError("The LLM returned an invalid routing response.")


def _message_content(response: Any) -> str:
    if isinstance(response, Mapping):
        content = response.get("content")
    else:
        content = getattr(response, "content", response)
    if isinstance(content, str) and content.strip():
        return content.strip()
    raise ValueError("The LLM returned an empty or non-text response.")


def _append_assistant_message(state: AgentState, content: str) -> list[AgentMessage]:
    messages = list(state.get("messages", []))
    messages.append({"role": "assistant", "content": content})
    return messages


def _selected_tools(decision: RouteDecision) -> list[AgentTool]:
    if decision.tools:
        unique_tools = list(dict.fromkeys(decision.tools))
        order = {
            "get_application_details": 0,
            "get_prediction": 1,
            "explain_prediction": 2,
            "get_model_comparison": 3,
            "get_dashboard_metrics": 4,
            "generate_report": 5,
        }
        return sorted(unique_tools, key=order.__getitem__)
    if decision.tool in _ALLOWED_TOOLS:
        return [decision.tool]
    return []


def _local_applicant_response(state: AgentState) -> str | None:
    """Render applicant-specific results locally, outside every LLM context."""
    selected_tools = state.get("selected_tools") or (
        [state["selected_tool"]]
        if state.get("selected_tool") is not None
        else []
    )
    applicant_tools = [name for name in selected_tools if name in _APPLICATION_TOOLS]
    if not applicant_tools:
        return None

    results = state.get("tool_results") or {}
    if not results and len(applicant_tools) == 1:
        candidate = state.get("tool_result")
        if isinstance(candidate, Mapping):
            results = {applicant_tools[0]: dict(candidate)}
    if not any(
        isinstance(results.get(name), Mapping)
        and results[name].get("status")
        in {"found", "available", "success", "partial"}
        for name in applicant_tools
    ):
        return None

    safe_results: dict[str, Any] = {}
    for name in selected_tools:
        result = results.get(name)
        if not isinstance(result, Mapping):
            safe_results[name] = {"status": "unavailable"}
            continue
        if name == "get_application_details":
            safe_results[name] = minimize_application_lookup(
                state.get("question", ""), result
            )
        elif name in _APPLICATION_TOOLS:
            safe_results[name] = redact_applicant_identifier_fields(result)
        else:
            safe_results[name] = result

    if len(selected_tools) == 1:
        content: Any = safe_results.get(selected_tools[0], {"status": "unavailable"})
    else:
        content = {
            "tool_results": safe_results,
            "tool_statuses": state.get("tool_statuses", {}),
        }
    summary = _applicant_summary(safe_results)
    header = "Applicant-specific results are returned without generative interpretation."
    if summary:
        # The sentences carry every retrieved value the answer needs. The raw
        # JSON that used to follow them ran together as one unreadable
        # paragraph in the dashboard; the full result stays in the state.
        return header + "\n\n" + "\n".join(summary)
    return (
        header
        + "\n\n```json\n"
        + json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n```"
    )


_LSTM_REASONS = {
    "no_installment_history": "the applicant has no installment payment history",
    "not_in_batch_scored_split": "LSTM scores exist only for the held-out test split",
}


def _model_label(result: Mapping[str, Any], default: str) -> str:
    name = result.get("model_name") if isinstance(result.get("model_name"), str) else default
    version = result.get("model_version")
    return f"{name} ({version})" if isinstance(version, str) and version else name


def _probability_text(value: Any, risk_level: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    level = f", {risk_level} risk" if isinstance(risk_level, str) and risk_level else ""
    return f"{float(value):.4f}{level}"


def _applicant_summary(results: Mapping[str, Any]) -> list[str]:
    """Plain sentences built only from retrieved values (no LLM involved)."""
    lines: list[str] = []
    prediction = results.get("get_prediction")
    if isinstance(prediction, Mapping) and prediction.get("status") == "available":
        text = _probability_text(prediction.get("probability"), prediction.get("risk_level"))
        if text is not None:
            lines.append(
                f"- {_model_label(prediction, 'XGBoost')}: probability of repayment "
                f"difficulty (TARGET=1) {text}."
            )
        lstm = prediction.get("lstm")
        if isinstance(lstm, Mapping):
            label = _model_label(lstm, "LSTM")
            lstm_text = _probability_text(lstm.get("probability"), lstm.get("risk_level"))
            if lstm.get("status") == "available" and lstm_text is not None:
                lines.append(f"- {label}: {lstm_text} (batch score from the saved test split).")
            elif lstm.get("status") == "no_prediction":
                reason = _LSTM_REASONS.get(str(lstm.get("reason")), "no LSTM score exists")
                lines.append(
                    f"- {label}: no_prediction ({reason}); the XGBoost score above is the fallback."
                )
            else:
                lines.append(f"- {label}: unavailable.")
    explanation = results.get("explain_prediction")
    if isinstance(explanation, Mapping) and explanation.get("status") == "available":
        if explanation.get("explanation_method") == "tree_shap":
            text = _probability_text(
                explanation.get("prediction_probability"), explanation.get("risk_level")
            )
            if text is not None and "get_prediction" not in results:
                lines.append(f"- {_model_label(explanation, 'XGBoost')}: probability {text}.")
            # Blank line: otherwise markdown folds this line into the list above.
            lines.extend([
                "",
                "Top contributing features (TreeSHAP in log-odds; associations, not causes):",
                "",
            ])
            for feature in explanation.get("top_features") or []:
                if not isinstance(feature, Mapping):
                    continue
                value = feature.get("shap_value")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                effect = str(feature.get("effect", "")).replace("_", " ")
                lines.append(f"- {feature.get('feature')}: {float(value):+.4f} ({effect})")
    return lines


def _state_tools(state: AgentState) -> list[str]:
    return list(
        state.get("selected_tools")
        or ([state["selected_tool"]] if state.get("selected_tool") is not None else [])
    )


def _report_response(state: AgentState) -> str | None:
    """A generated report is returned as its deterministic markdown (no LLM)."""
    if _state_tools(state) != ["generate_report"]:
        return None
    result = state.get("tool_result")
    if not isinstance(result, Mapping) or result.get("status") not in {
        "partial",
        "complete",
        "available",
    }:
        return None
    markdown = result.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return None
    prefix = "Report generated from the platform's data sources (no generative interpretation)."
    if result.get("source_mode") == "mock":
        prefix += " The source is synthetic mock/demo data, for illustration only."
    return f"{prefix}\n\n{markdown}"


_DETERMINISTIC_PREFIX = "From the platform's data sources (no generative interpretation)."


def _count(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return f"{int(value):,}"


def _metrics_response(state: AgentState) -> str | None:
    """Dashboard metrics rendered from the tool result.

    A 3B model on CPU mis-copied counts in the live evaluation, so these
    numbers are never re-typed by the LLM.
    """
    if _state_tools(state) != ["get_dashboard_metrics"]:
        return None
    return _render_dashboard_metrics(state.get("tool_result"))


def _render_dashboard_metrics(result: Any) -> str | None:
    if not isinstance(result, Mapping) or result.get("status") != "available":
        return None
    metrics = result.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    total = _count(metrics.get("total_applications"))
    predictions = _count(metrics.get("prediction_count"))
    if total is None or predictions is None:
        return None
    split = metrics.get("prediction_split") or "saved"
    lines = [
        f"Dashboard metrics. {_DETERMINISTIC_PREFIX}",
        f"- Applications in the dataset: {total}",
        f"- XGBoost predictions on the {split} split: {predictions}",
    ]
    outcomes = metrics.get("predicted_outcomes")
    threshold = metrics.get("decision_threshold")
    if isinstance(outcomes, Mapping):
        difficulty = _count(outcomes.get("repayment_difficulty"))
        no_difficulty = _count(outcomes.get("no_defined_repayment_difficulty"))
        if difficulty is not None and no_difficulty is not None:
            rule = (
                f" (probability {threshold:.2f} or more)"
                if isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
                else ""
            )
            lines.append(
                f"- Predicted repayment difficulty{rule}: {difficulty}; "
                f"no defined repayment difficulty: {no_difficulty}"
            )
    distribution = metrics.get("risk_distribution")
    bands = metrics.get("risk_bands")
    if isinstance(distribution, Mapping):
        low = medium = None
        if isinstance(bands, Mapping):
            low, medium = bands.get("low_upper"), bands.get("medium_upper")
        ranges = (
            {
                "LOW": f"below {low:.2f}",
                "MEDIUM": f"{low:.2f} to below {medium:.2f}",
                "HIGH": f"{medium:.2f} or more",
            }
            if all(isinstance(v, (int, float)) for v in (low, medium))
            else {}
        )
        parts = [
            f"{level} {_count(distribution.get(level))}"
            + (f" ({ranges[level]})" if level in ranges else "")
            for level in ("LOW", "MEDIUM", "HIGH")
            if _count(distribution.get(level)) is not None
        ]
        if parts:
            lines.append("- Risk bands: " + ", ".join(parts))
    # Blank lines keep the source notes out of the last list item in markdown.
    source = metrics.get("source")
    if source:
        lines.extend(["", f"Source: {source}."])
    if result.get("source_mode") == "mock":
        lines.extend(["", "The source is synthetic mock/demo data, for illustration only."])
    return "\n".join(lines)


def _metric_value(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    if math.isnan(value) or math.isinf(value):
        return "n/a"
    return f"{value:.4f}"


def _comparison_response(state: AgentState) -> str | None:
    """XGBoost vs LSTM comparison rendered from the artifact (no LLM).

    In the live evaluation the 3B model turned the caveat around ("valid
    because both were trained on the same applicants"), so the caveat is
    always quoted verbatim.
    """
    if _state_tools(state) != ["get_model_comparison"]:
        return None
    return _render_comparison(state.get("tool_result"))


def _render_comparison(result: Any) -> str | None:
    if (
        not isinstance(result, Mapping)
        or result.get("comparison_available") is not True
        or "n_test_applicants" not in result
    ):
        return None
    models = result.get("models")
    if not isinstance(models, Mapping) or not {"XGBoost", "LSTM"} <= set(models):
        return None
    xgboost, lstm = models["XGBoost"], models["LSTM"]
    if not isinstance(xgboost, Mapping) or not isinstance(lstm, Mapping):
        return None
    applicants = _count(result.get("n_test_applicants")) or "n/a"
    lines = [
        f"XGBoost vs LSTM on the same {applicants} held-out test applicants. "
        f"{_DETERMINISTIC_PREFIX}",
        "",
        "| Metric | XGBoost | LSTM |",
        "|---|---|---|",
    ]
    for metric in xgboost:
        lines.append(
            f"| {metric} | {_metric_value(xgboost.get(metric))} | "
            f"{_metric_value(lstm.get(metric))} |"
        )
    thresholds = result.get("thresholds")
    if isinstance(thresholds, Mapping):
        shown = [
            f"{name} {value:.2f}"
            for name, value in thresholds.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if shown:
            lines.extend(["", "Decision thresholds: " + ", ".join(shown) + "."])
    bootstrap = result.get("bootstrap")
    if isinstance(bootstrap, Mapping) and isinstance(bootstrap.get("metrics_won"), Mapping):
        won = bootstrap["metrics_won"]
        compared = bootstrap.get("metrics_compared")
        significance = (
            " Every difference is significant."
            if bootstrap.get("all_differences_significant") is True
            else ""
        )
        lines.extend([
            "",
            f"Paired bootstrap ({bootstrap.get('n_resamples')} resamples): XGBoost better on "
            f"{won.get('XGBoost')} of {compared} metrics, LSTM on {won.get('LSTM')}.{significance}",
        ])
    # One paragraph per note: single newlines run together in markdown.
    note = result.get("comparison_note")
    if isinstance(note, str) and note:
        lines.extend(["", f"Caveat: {note}"])
    source = result.get("source")
    if source:
        lines.extend(["", f"Source: {source}."])
    return "\n".join(lines)


def _platform_metrics_response(state: AgentState) -> str | None:
    """Model comparison + dashboard counts, both rendered from the artifacts.

    Used for generic questions such as "can you tell me about the metrics".
    A section whose source could not be read says so; nothing is filled in.
    """
    if _state_tools(state) != ["get_model_comparison", "get_dashboard_metrics"]:
        return None
    tool_result = state.get("tool_result")
    if not isinstance(tool_result, Mapping):
        return None
    results = tool_result.get("tool_results")
    if not isinstance(results, Mapping):
        return None
    comparison = _render_comparison(results.get("get_model_comparison"))
    dashboard = _render_dashboard_metrics(results.get("get_dashboard_metrics"))
    if comparison is None and dashboard is None:
        return None
    return "\n\n".join([
        "**Model evaluation (XGBoost vs LSTM)**",
        comparison or "The model comparison is not available right now.",
        "**Dashboard metrics**",
        dashboard or "The dashboard metrics are not available right now.",
    ])


# Only the fields a question needs are sent to the LLM: no paths, hashes,
# duplicated tables, or fields a small local model tends to misread.
_COMPARISON_EVIDENCE_KEYS = (
    "n_test_applicants",
    "models",
    "bootstrap",
    "comparison_available",
    "comparison_note",
    "source_mode",
)


def _risk_band_text(bands: Any) -> str | None:
    if not isinstance(bands, Mapping):
        return None
    low, medium = bands.get("low_upper"), bands.get("medium_upper")
    if not all(isinstance(value, (int, float)) for value in (low, medium)):
        return None
    return (
        f"LOW: probability below {low:.2f}; MEDIUM: {low:.2f} to below {medium:.2f}; "
        f"HIGH: {medium:.2f} or more"
    )


def _llm_evidence(state: AgentState, tool_result: Any) -> Any:
    tools_used = _state_tools(state)
    if not isinstance(tool_result, Mapping):
        return tool_result
    if tools_used == ["get_model_comparison"] and "n_test_applicants" in tool_result:
        return {key: tool_result[key] for key in _COMPARISON_EVIDENCE_KEYS if key in tool_result}
    if tools_used == ["get_dashboard_metrics"] and isinstance(tool_result.get("metrics"), Mapping):
        metrics = dict(tool_result["metrics"])
        bands = _risk_band_text(metrics.pop("risk_bands", None))
        threshold = metrics.pop("decision_threshold", None)
        if bands is not None:
            metrics["risk_band_definitions"] = bands
        if isinstance(threshold, (int, float)) and not isinstance(threshold, bool):
            metrics["predicted_outcome_rule"] = (
                f"probability {threshold:.2f} or more counts as predicted repayment difficulty"
            )
        return {**tool_result, "metrics": metrics}
    return tool_result


def _result_status(result: Mapping[str, Any]) -> str:
    status = result.get("status")
    if status in {
        "invalid",
        "not_found",
        "no_prediction",
        "model_unavailable",
        "explanation_unavailable",
        "unavailable",
        "error",
    }:
        return str(status)
    if status == "invalid_id":
        return "invalid_input"
    if status == "duplicate":
        return "unavailable"
    if status == "partial":
        return "partial"
    if status == "success":
        return "success"
    if status == "complete":
        return "success"
    if status in {"found", "available"}:
        return "answered"
    return "invalid"


def build_agent_graph(
    model: BaseChatModel | None = None,
) -> CompiledStateGraph[AgentState, Any, Any, Any]:
    """Build the single-agent workflow, optionally injecting a test/custom model."""
    selected_model = model

    def resolve_model() -> BaseChatModel:
        nonlocal selected_model
        if selected_model is None:
            selected_model = _create_chat_model()
        return selected_model

    def route_request(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "").strip()
        if not question:
            return {
                "status": "invalid_input",
                "selected_tool": None,
                "tool_arguments": {},
                "error": "A non-empty question is required.",
            }
        if _DECISION_REQUEST_PATTERN.search(question):
            return {
                "status": "unsupported_request",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "last_intent": "unsupported",
                "current_application_id": None,
            }
        current_application_id = state.get("current_application_id")
        last_intent = state.get("last_intent")
        try:
            decision = _decision_from_model(
                resolve_model(),
                question,
                current_application_id=current_application_id,
                last_intent=last_intent,
            )
        except AgentConfigurationError:
            raise
        except Exception as error:
            fallback = (
                _keyword_route(question) if _provider_unavailable(error) else None
            )
            if fallback is None:
                logger.error("Agent request routing failed (%s).", type(error).__name__)
                return {
                    "status": "error",
                    "selected_tool": None,
                    "selected_tools": [],
                    "tool_arguments": {},
                    "error": f"routing_failed:{type(error).__name__}",
                }
            # The LLM service is unavailable (quota, overload, network): a
            # clear request is routed by keyword; its answer is built from
            # the tool results as usual.
            logger.warning(
                "LLM router unavailable (%s); keyword routing used.", type(error).__name__
            )
            decision = fallback
        decision = _ground_metrics_decision(
            decision, question, current_application_id=current_application_id
        )

        if decision.needs_clarification:
            return {
                "status": "needs_clarification",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "last_intent": "clarification",
            }
        if decision.tool == "unsupported":
            return {
                "status": "unsupported_request",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "last_intent": "unsupported",
                "current_application_id": None,
            }
        if decision.tool == "general":
            return {
                "status": "pending",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "last_intent": "general",
                "current_application_id": None,
            }

        selected_tools = _selected_tools(decision)
        if not selected_tools:
            return {
                "status": "needs_clarification",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "last_intent": "clarification",
            }
        if any(tool_name not in _ALLOWED_TOOLS for tool_name in selected_tools):
            return {
                "status": "error",
                "selected_tool": None,
                "selected_tools": [],
                "tool_arguments": {},
                "error": "invalid_tool_selection",
            }

        application_tools = [
            tool_name for tool_name in selected_tools
            if tool_name in _APPLICATION_TOOLS
        ]
        application_id: int | None = None
        if application_tools:
            application_id, validation_error = _extract_application_id(question)
            if validation_error is not None:
                return {
                    "status": "invalid_input",
                    "selected_tool": None,
                    "selected_tools": [],
                    "tool_arguments": {},
                    "error": validation_error,
                    "current_application_id": None,
                    "last_intent": "invalid_input",
                }
            if application_id is None:
                has_context_reference = bool(
                    _CONTEXT_REFERENCE_PATTERN.search(question)
                )
                is_explanation_followup = (
                    "explain_prediction" in application_tools
                    and bool(
                        {"get_prediction", "explain_prediction"}.intersection(
                            (last_intent or "").split("+")
                        )
                    )
                )
                if (
                    current_application_id is not None
                    and (has_context_reference or is_explanation_followup)
                ):
                    application_id = current_application_id
                else:
                    return {
                        "status": "needs_clarification",
                        "selected_tool": None,
                        "selected_tools": [],
                        "tool_arguments": {},
                        "last_intent": "clarification",
                    }

        if application_id is not None:
            if (
                isinstance(application_id, bool)
                or not isinstance(application_id, int)
                or application_id <= 0
            ):
                return {
                    "status": "invalid_input",
                    "selected_tool": None,
                    "selected_tools": [],
                    "tool_arguments": {},
                    "error": "Application ID must be a positive integer.",
                }
            arguments: dict[str, int | str] = {"application_id": application_id}
            intent = "+".join(selected_tools)
            retained_id = application_id
        else:
            arguments = {}
            if "generate_report" in selected_tools:
                report_periods = re.findall(
                    r"\b(\d+\s*(?:d|days?)|all)\b", question, re.IGNORECASE
                )
                if report_periods:
                    period = re.sub(r"\s+", "", report_periods[0]).lower()
                    if period.endswith("days"):
                        period = period[:-4] + "d"
                    elif period.endswith("day"):
                        period = period[:-3] + "d"
                    arguments["period"] = period
                else:
                    arguments["period"] = "all"
            intent = "+".join(selected_tools)
            retained_id = None
        return {
            "status": "pending",
            "selected_tool": selected_tools[0],
            "selected_tools": selected_tools,
            "tool_arguments": arguments,
            "current_application_id": retained_id,
            "last_intent": intent,
        }

    def execute_tool(state: AgentState) -> dict[str, Any]:
        selected_tools = state.get("selected_tools") or (
            [state["selected_tool"]]
            if state.get("selected_tool") is not None
            else []
        )
        if not selected_tools or any(
            selected_tool not in _ALLOWED_TOOLS
            for selected_tool in selected_tools
        ):
            return {
                "status": "error",
                "error": "invalid_tool_selection",
                "tool_result": None,
                "tool_results": {},
                "tool_statuses": {},
            }

        arguments = state.get("tool_arguments", {})
        question_id, validation_error = _extract_application_id(
            state.get("question", "")
        )
        application_id = arguments.get("application_id")
        has_application_tool = any(
            selected_tool in _APPLICATION_TOOLS
            for selected_tool in selected_tools
        )
        if has_application_tool and (
            isinstance(application_id, bool)
            or not isinstance(application_id, int)
            or application_id <= 0
            or (
                question_id is not None
                and question_id != application_id
            )
            or validation_error is not None
        ):
            return {
                "status": "invalid_input",
                "error": validation_error or "Application ID validation failed.",
                "tool_result": None,
                "tool_results": {},
                "tool_statuses": {},
            }
        if not has_application_tool and set(arguments) - {"period"}:
            return {
                "status": "invalid_input",
                "error": "Unexpected tool arguments were rejected.",
                "tool_result": None,
                "tool_results": {},
                "tool_statuses": {},
            }

        results: dict[str, dict[str, Any]] = {}
        statuses: dict[str, str] = {}
        execution_errors: list[str] = []
        for selected_tool in selected_tools:
            tool_arguments: dict[str, int | str] = {}
            if selected_tool in _APPLICATION_TOOLS:
                # The ID comes from Python extraction or the session context, never the router.
                tool_arguments["application_id"] = int(application_id)
            elif selected_tool == "generate_report":
                period = arguments.get("period", "all")
                if not isinstance(period, str):
                    return {
                        "status": "invalid_input",
                        "error": "Report period must be one of 7d, 30d, 90d, or all.",
                        "tool_result": None,
                        "tool_results": {},
                        "tool_statuses": {},
                    }
                tool_arguments["period"] = period
            try:
                result = _ALLOWED_TOOLS[selected_tool](**tool_arguments)
                if not isinstance(result, dict):
                    raise TypeError("Agent tools must return a dictionary.")
                json.dumps(result, allow_nan=False)
                if selected_tool in {"get_prediction", "explain_prediction"}:
                    result_application_id = result.get("application_id")
                    if (
                        result_application_id is not None
                        and (
                            isinstance(result_application_id, bool)
                            or result_application_id != application_id
                        )
                    ):
                        raise ValueError("Prediction result application ID mismatch.")
                    if (
                        result.get("status") in {"available", "success"}
                        and result_application_id != application_id
                    ):
                        raise ValueError("Prediction result application ID is missing.")
                if result.get("status") not in {
                    "complete",
                    "available",
                    "success",
                    "found",
                    "partial",
                    "unavailable",
                    "invalid",
                    "invalid_id",
                    "duplicate",
                    "not_found",
                    "no_prediction",
                    "model_unavailable",
                    "explanation_unavailable",
                    "error",
                }:
                    result = {
                        "status": "invalid",
                        "message": "The tool returned an unexpected or malformed result.",
                    }
                status = _result_status(result)
            except Exception as error:
                logger.error(
                    "Agent tool %s failed (%s).",
                    selected_tool,
                    type(error).__name__,
                )
                result = {
                    "status": "error",
                    "message": "The requested data could not be retrieved safely.",
                }
                status = "error"
                execution_errors.append(f"tool_failed:{type(error).__name__}")
            results[selected_tool] = result
            statuses[selected_tool] = status

        if len(results) == 1:
            tool_result = next(iter(results.values()))
            overall_status = next(iter(statuses.values()))
        else:
            successful = sum(
                status in {"answered", "success"} for status in statuses.values()
            )
            if successful == len(statuses):
                overall_status = "answered"
            elif successful:
                overall_status = "partial"
            elif len(set(statuses.values())) == 1:
                overall_status = next(iter(statuses.values()))
            else:
                overall_status = "error"
            tool_result = {
                "tool_results": results,
                "tool_statuses": statuses,
                "source_mode": "configured",
            }

        try:
            json.dumps(tool_result, allow_nan=False)
        except (TypeError, ValueError):
            return {
                "status": "invalid",
                "error": "The tool result was not JSON serializable.",
                "tool_result": None,
                "tool_results": results,
                "tool_statuses": statuses,
            }
        return {
            "tool_result": tool_result,
            "tool_results": results,
            "tool_statuses": statuses,
            "status": overall_status,
            "error": (
                execution_errors[0]
                if len(execution_errors) == 1
                else "multiple_tool_failures"
                if execution_errors
                else None
            ),
        }

    def generate_response(state: AgentState) -> dict[str, Any]:
        status = state.get("status", "pending")
        error = state.get("error")
        tool_result = state.get("tool_result")

        if status == "needs_clarification":
            answer = "Which application ID should I use? Please provide a positive integer ID."
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status in {"invalid_input", "invalid"}:
            answer = error or "The request contains invalid input."
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        local_applicant_answer = _local_applicant_response(state)
        if local_applicant_answer is not None:
            return {
                "final_response": local_applicant_answer,
                "messages": _append_assistant_message(state, local_applicant_answer),
            }
        report_answer = (
            _report_response(state)
            or _metrics_response(state)
            or _comparison_response(state)
        )
        platform_answer = _platform_metrics_response(state)
        if platform_answer is not None:
            return {
                # A missing section stays visible as "partial".
                "status": "partial" if status == "partial" else "answered",
                "final_response": platform_answer,
                "messages": _append_assistant_message(state, platform_answer),
            }
        if report_answer is not None:
            return {
                "status": "answered",
                "final_response": report_answer,
                "messages": _append_assistant_message(state, report_answer),
            }
        comparison_result = None
        if state.get("selected_tool") == "get_model_comparison":
            comparison_result = tool_result
        elif isinstance(tool_result, Mapping):
            tool_results = tool_result.get("tool_results")
            if isinstance(tool_results, Mapping):
                candidate = tool_results.get("get_model_comparison")
                if isinstance(candidate, Mapping):
                    comparison_result = candidate
        if (
            comparison_result is not None
            and comparison_result.get("comparison_available") is False
        ):
            note = comparison_result.get("comparison_note")
            answer = (
                "A direct model comparison is not justified. "
                f"{note if isinstance(note, str) and note else 'Evaluation protocol comparability is unavailable.'}\n"
                f"{json.dumps(redact_applicant_identifier_fields(tool_result), ensure_ascii=False, indent=2, allow_nan=False)}"
            )
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status in {"not_found", "no_prediction", "model_unavailable"}:
            messages = {
                "not_found": "No application was found for that ID.",
                "no_prediction": "No prediction is available for that application.",
                "model_unavailable": "The prediction model is unavailable.",
            }
            answer = messages[status]
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status == "explanation_unavailable":
            answer = (
                "The prediction is available, but its SHAP explanation is "
                "unavailable. No feature contributions can be reported."
            )
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status == "unsupported_request":
            answer = (
                "I can provide application information and retrieved model outputs, "
                "but I cannot approve or reject applications or make lending decisions."
            )
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status == "error":
            answer = "I couldn't safely complete that request. Please try again later."
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if status == "partial" and tool_result is not None:
            source_mode = tool_result.get("source_mode")
            prefix = (
                "Partial results were returned. Missing values are unavailable; "
                "the data below contains only retrieved values."
            )
            if comparison_result is not None and comparison_result.get(
                "comparison_available"
            ) is False:
                note = comparison_result.get("comparison_note")
                prefix += (
                    " A direct model comparison is not justified. "
                    f"{note if isinstance(note, str) and note else ''}"
                )
            if source_mode == "mock":
                prefix += " The source is synthetic mock/demo data, for illustration only."
            answer = (
                f"{prefix}\n"
                f"{json.dumps(redact_applicant_identifier_fields(tool_result), ensure_ascii=False, indent=2, allow_nan=False)}"
            )
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }
        if tool_result is not None and status in {"unavailable", "invalid"}:
            source_mode = tool_result.get("source_mode")
            prefix = "The retrieved result is unavailable."
            if status == "invalid":
                prefix = "The retrieved result was invalid and cannot be interpreted."
            if source_mode == "mock":
                prefix += " The source is synthetic mock/demo data, for illustration only."
            message = tool_result.get("message")
            answer = f"{prefix} {message}" if isinstance(message, str) and message else prefix
            return {
                "final_response": answer,
                "messages": _append_assistant_message(state, answer),
            }

        try:
            model_response = resolve_model().invoke(
                [
                    SystemMessage(
                        content=prompts.RESPONSE_SYSTEM_PROMPT.format(
                            platform_facts=prompts.PLATFORM_FACTS
                        )
                    ),
                    HumanMessage(
                        content=json.dumps(
                            {
                                "question": state.get("question", ""),
                                "tool_result": _llm_evidence(state, tool_result),
                            },
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    ),
                ]
            )
            answer = _message_content(model_response)
            if (
                tool_result is not None
                and tool_result.get("source_mode") == "mock"
                and not answer.lower().startswith(
                    "synthetic mock/demo data (illustrative only):"
                )
            ):
                answer = f"Synthetic mock/demo data (illustrative only): {answer}"
        except AgentConfigurationError:
            raise
        except Exception as error:
            logger.error(
                "Agent response generation failed (%s).",
                type(error).__name__,
            )
            return {
                "status": "error",
                "error": f"response_failed:{type(error).__name__}",
                "final_response": "I couldn't safely generate a response. Please try again later.",
                "messages": _append_assistant_message(
                    state,
                    "I couldn't safely generate a response. Please try again later.",
                ),
            }

        return {
            "status": "success" if status == "success" else "answered",
            "final_response": answer,
            "messages": _append_assistant_message(state, answer),
        }

    def route_after_selection(state: AgentState) -> str:
        if state.get("status") in {
            "needs_clarification",
            "invalid_input",
            "unsupported_request",
            "error",
        }:
            return "generate_response"
        if state.get("selected_tool") is not None:
            return "execute_tool"
        return "generate_response"

    workflow = StateGraph(AgentState)
    workflow.add_node("route_request", route_request)
    workflow.add_node("execute_tool", execute_tool)
    workflow.add_node("generate_response", generate_response)
    workflow.add_edge(START, "route_request")
    workflow.add_conditional_edges(
        "route_request",
        route_after_selection,
        {
            "execute_tool": "execute_tool",
            "generate_response": "generate_response",
        },
    )
    workflow.add_edge("execute_tool", "generate_response")
    workflow.add_edge("generate_response", END)
    return workflow.compile()


def run_agent(
    question: str,
    *,
    model: BaseChatModel | None = None,
    context: AgentConversationContext | None = None,
) -> AgentState:
    """Run one turn, optionally updating caller-owned session context."""
    if not isinstance(question, str) or not question.strip():
        return AgentState(
            question=question if isinstance(question, str) else "",
            messages=[],
            selected_tool=None,
            selected_tools=[],
            tool_arguments={},
            tool_result=None,
            tool_results={},
            tool_statuses={},
            final_response="A non-empty question is required.",
            status="invalid_input",
            error="A non-empty question is required.",
        )
    graph = build_agent_graph(model)
    initial_state = AgentState(
        question=question.strip(),
        messages=[{"role": "user", "content": question.strip()}],
        selected_tool=None,
        selected_tools=[],
        tool_arguments={},
        tool_result=None,
        tool_results={},
        tool_statuses={},
        current_application_id=(
            context.current_application_id if context is not None else None
        ),
        last_intent=context.last_intent if context is not None else None,
        final_response="",
        status="pending",
        error=None,
    )
    result = graph.invoke(initial_state)
    if context is not None:
        context.current_application_id = result.get("current_application_id")
        context.last_intent = result.get("last_intent")
    return result
