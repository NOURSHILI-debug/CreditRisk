"""Gemini provider (OpenAI-compatible endpoint): configuration only, no network."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from agent import graph


class FakeChatOpenAI:
    instances: list["FakeChatOpenAI"] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        FakeChatOpenAI.instances.append(self)

    def with_fallbacks(self, fallbacks: list["FakeChatOpenAI"]) -> dict[str, object]:
        return {"primary": self, "fallbacks": fallbacks}


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> type[FakeChatOpenAI]:
    FakeChatOpenAI.instances = []
    module = ModuleType("langchain_openai")
    module.ChatOpenAI = FakeChatOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", module)
    monkeypatch.setenv("AGENT_LLM_PROVIDER", "gemini")
    for name in (
        "AGENT_LLM_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_BASE_URL",
        "GEMINI_FALLBACK_MODELS",
        "GEMINI_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)
    # Never read the developer's real .env in tests.
    monkeypatch.setattr(graph, "_PROJECT_ENV_FILE", tmp_path / "missing.env")
    return FakeChatOpenAI


def test_gemini_uses_the_openai_compatible_endpoint_with_failover(
    fake_openai: type[FakeChatOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    model = graph._create_chat_model()

    primary, fallback, second_fallback = fake_openai.instances
    assert model == {"primary": primary, "fallbacks": [fallback, second_fallback]}
    assert primary.kwargs == {
        "model": "gemini-2.5-flash-lite",
        "api_key": "test-gemini-key",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "temperature": 0,
        "timeout": 60,
        "max_retries": 1,
        "reasoning_effort": "minimal",
    }
    assert fallback.kwargs["model"] == "gemini-3.5-flash-lite"
    assert fallback.kwargs["api_key"] == "test-gemini-key"
    # Each model has its own free-tier daily quota.
    assert second_fallback.kwargs["model"] == "gemini-flash-lite-latest"


def test_gemini_overrides_and_no_fallback(
    fake_openai: type[FakeChatOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("AGENT_LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    monkeypatch.setenv("GEMINI_REASONING_EFFORT", "low")

    model = graph._create_chat_model()

    assert isinstance(model, FakeChatOpenAI)
    assert model.kwargs["model"] == "gemini-3.5-flash-lite"
    assert model.kwargs["reasoning_effort"] == "low"


def test_gemini_key_comes_from_the_project_env_file(
    fake_openai: type[FakeChatOpenAI], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nOPENAI_API_KEY=\nexport GEMINI_API_KEY=\"from-dotenv\"\nOTHER=x\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(graph, "_PROJECT_ENV_FILE", env_file)

    graph._create_chat_model()

    assert fake_openai.instances[0].kwargs["api_key"] == "from-dotenv"


def test_environment_key_wins_over_the_env_file(
    fake_openai: type[FakeChatOpenAI], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file # note\n", encoding="utf-8")
    monkeypatch.setattr(graph, "_PROJECT_ENV_FILE", env_file)
    assert graph.gemini_api_key() == "from-file"

    monkeypatch.setenv("GEMINI_API_KEY", "from-environment")
    assert graph.gemini_api_key() == "from-environment"


def test_gemini_without_a_key_is_a_configuration_error(
    fake_openai: type[FakeChatOpenAI],
) -> None:
    with pytest.raises(graph.AgentConfigurationError, match="GEMINI_API_KEY is required"):
        graph._create_chat_model()
    assert fake_openai.instances == []


def test_gemini_routes_with_function_calling(monkeypatch: pytest.MonkeyPatch) -> None:
    class Router:
        options: dict[str, object] = {}

        def with_structured_output(self, schema: object, **kwargs: object) -> "Router":
            Router.options = kwargs
            return self

        def invoke(self, _messages: object) -> dict[str, list[str]]:
            return {"tools": ["get_model_comparison"]}

    monkeypatch.setenv("AGENT_LLM_PROVIDER", "gemini")

    decision = graph._decision_from_model(Router(), "Compare the models.")  # type: ignore[arg-type]

    assert decision.tools == ["get_model_comparison"]
    assert Router.options == {"method": "function_calling"}
