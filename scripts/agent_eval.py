"""Run the five-question agent evaluation against the live API and local Ollama.

Expected facts are read from the API (real artifacts) before the agent runs;
each answer must contain them. Nothing here calls a paid API.

PowerShell, with the API running on http://127.0.0.1:8000 and Ollama started:

    .venv\\Scripts\\python.exe scripts\\agent_eval.py --model qwen2.5:3b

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
    parser.add_argument("--model", default=os.environ.get("AGENT_LLM_MODEL", "qwen2.5:3b"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "agent_eval")
    args = parser.parse_args(argv)

    # Local Ollama only: never fall through to a paid provider.
    os.environ["AGENT_LLM_PROVIDER"] = "ollama"
    os.environ["AGENT_LLM_MODEL"] = args.model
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
        "model": args.model,
        "provider": "ollama",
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
    out_path = args.out_dir / f"{args.model.replace(':', '-')}.json"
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
