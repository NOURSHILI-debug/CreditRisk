"""Run the five-question agent evaluation against the live API and an LLM.

Expected facts are read from the API (real artifacts) before the agent runs;
each answer must contain them. Providers: the Gemini API free tier (key in
GEMINI_API_KEY or the project's .env) or local Ollama. OpenAI is never used.

PowerShell, with the API running on http://127.0.0.1:8000:

    .venv\\Scripts\\python.exe scripts\\agent_eval.py --provider gemini
    .venv\\Scripts\\python.exe scripts\\agent_eval.py --provider ollama --model qwen2.5:3b

Writes the results to reports/agent_eval/<model>.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--provider",
        choices=("gemini", "ollama"),
        default=os.environ.get("AGENT_LLM_PROVIDER", "ollama")
        if os.environ.get("AGENT_LLM_PROVIDER") in {"gemini", "ollama"}
        else "ollama",
    )
    parser.add_argument("--model", default=None, help="Default: the provider's default model.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "agent_eval")
    args = parser.parse_args(argv)

    # Only Gemini or local Ollama: never fall through to OpenAI.
    from agent.graph import DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_MODEL

    model_name = args.model or (
        DEFAULT_GEMINI_MODEL if args.provider == "gemini" else DEFAULT_OLLAMA_MODEL
    )
    os.environ["AGENT_LLM_PROVIDER"] = args.provider
    os.environ["AGENT_LLM_MODEL"] = model_name
    os.environ.setdefault("CREDIT_RISK_API_URL", "http://127.0.0.1:8000")

    from agent.eval_five import collect_sources, expected_facts, run_eval
    from agent.graph import _create_chat_model, run_agent
    from dashboard import data_access

    data_access.set_data_mode("api")
    facts = expected_facts(collect_sources(data_access))
    model = _create_chat_model()
    results = run_eval(lambda question: run_agent(question, model=model), facts)

    passed = sum(result.passed for result in results)
    latencies = [result.latency_seconds for result in results]
    summary = {
        "model": model_name,
        "provider": args.provider,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passed": passed,
        "total": len(results),
        "latency_seconds": {
            "mean": round(sum(latencies) / len(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "results": [result.as_dict() for result in results],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{model_name.replace(':', '-')}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        print(
            f"{mark} {result.key:<12} {result.latency_seconds:6.1f}s "
            f"tools={result.selected_tools} missing={result.facts_missing}"
        )
    print(f"{passed}/{len(results)} passed; mean latency {summary['latency_seconds']['mean']}s")
    print(f"Results: {out_path.relative_to(ROOT)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
