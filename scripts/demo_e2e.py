"""Prove the Definition of Done end to end on real project data.

Each step prints PASS or FAIL and the evidence:

1. Preflight: Redpanda, the API, S3 access (``--storage s3``), Ollama.
2. Pick held-out test applicants that were never replayed (plus one without
   installment history), so every count below must grow.
3. Replay them through Kafka with one deliberately invalid event.
4. Consumer: valid events -> raw/, the invalid event -> rejected/ + DLQ topic.
5. Lambda (S3) or the local runner -> processed/ Parquet.
6. Scorer -> predictions/ (a second run scores nothing: idempotent).
7. API: XGBoost score + explanation, LSTM score or no_prediction with the
   XGBoost fallback, stored predictions visible.
8. Dashboard: the five data views render from the API without errors and the
   new events appear in the predictions feed.
9. Agent: the five evaluation questions pass with local Ollama, a report is
   generated, and the agent answers for a freshly replayed applicant.

Prerequisites: Redpanda running (docker start redpanda), the API running in
the same storage mode, Ollama running with qwen2.5:3b (unless --skip-agent).

PowerShell:
    .venv\\Scripts\\python.exe scripts\\demo_e2e.py --storage s3
    .venv\\Scripts\\python.exe scripts\\demo_e2e.py --storage local --skip-agent
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

CSV_PATH = ROOT / "data" / "raw" / "application_train.csv"
LSTM_DIR = ROOT / "models" / "local_lstm_v1"
LOCAL_LAKE = ROOT / "local_lake"
DEFAULT_BUCKET = "credit-risk-498265543404"
API_URL = os.environ.get("CREDIT_RISK_API_URL", "http://127.0.0.1:8000")
LABEL = "Simulated streaming (historical replay)"


class Steps:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, step: str, ok: bool, detail: str) -> bool:
        self.rows.append({"step": step, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {step}: {detail}", flush=True)
        return bool(ok)

    @property
    def ok(self) -> bool:
        return all(row["ok"] for row in self.rows)


def child_env(storage: str, bucket: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
    env["PYTHONIOENCODING"] = "utf-8"
    if storage == "s3":
        env["CREDIT_RISK_BUCKET"] = bucket
    else:
        env.pop("CREDIT_RISK_BUCKET", None)
    return env


def run_module(
    module: str, args: list[str], env: dict[str, str], timeout: int = 600
) -> str:
    completed = subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"{module} exited {completed.returncode}: {output[-800:]}")
    return output


def summary_counts(output: str) -> dict[str, int]:
    line = next(
        (line for line in reversed(output.splitlines()) if line.startswith("Summary:")),
        "",
    )
    counts: dict[str, int] = {}
    for part in line.removeprefix("Summary:").split(","):
        key, _, value = part.strip().partition("=")
        if value.strip().isdigit():
            counts[key] = int(value)
    return counts


def lake_counts(reader: Any) -> dict[str, int]:
    from monitoring.pipeline_status import build_status

    status = build_status(reader)
    if status["status"] != "available":
        raise RuntimeError(status["message"])
    return dict(status["counts"])


def dlq_messages() -> int | None:
    try:
        from confluent_kafka import Consumer, TopicPartition

        from ingestion.kafka_consumer import DEFAULT_BOOTSTRAP_SERVERS, DLQ_TOPIC

        consumer = Consumer(
            {
                "bootstrap.servers": DEFAULT_BOOTSTRAP_SERVERS,
                "group.id": "credit-risk-demo-e2e-offsets",
                "enable.auto.commit": False,
            }
        )
        try:
            topic = consumer.list_topics(DLQ_TOPIC, timeout=10).topics.get(DLQ_TOPIC)
            if topic is None or topic.error is not None:
                return 0
            return sum(
                consumer.get_watermark_offsets(
                    TopicPartition(DLQ_TOPIC, p), timeout=10
                )[1]
                for p in topic.partitions
            )
        finally:
            consumer.close()
    except Exception:
        return None


def wait_for(check: Callable[[], Any], timeout: float, interval: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value or time.monotonic() > deadline:
            return value
        time.sleep(interval)


def _invalid_demo_id(application_id: int) -> str:
    # Same id the producer gives the deliberately invalid copy (--invalid-count).
    import uuid

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"credit-risk:invalid-demo:{application_id}")
    )


def pick_applicants(keys: list[str], count: int) -> tuple[list[int], int | None]:
    """Held-out test applicants never replayed before (valid or invalid copy)."""
    import numpy as np
    import pandas as pd

    from ingestion.kafka_producer import _event_id

    seen = {key.rsplit("/", 1)[-1].rsplit(".", 1)[0] for key in keys}

    def fresh_id(application_id: int) -> bool:
        return (
            _event_id(application_id) not in seen
            and _invalid_demo_id(application_id) not in seen
        )

    scored = pd.read_csv(LSTM_DIR / "test_predictions.csv", usecols=["SK_ID_CURR"])
    fresh = [int(i) for i in scored["SK_ID_CURR"] if fresh_id(int(i))][:count]
    no_history = np.load(LSTM_DIR / "cache" / "test_no_history_ids.npy")
    fresh_no_history = next((int(i) for i in no_history if fresh_id(int(i))), None)
    return fresh, fresh_no_history


def _p(value: Any) -> str:
    """Probability as shown everywhere else (4 decimals), or n/a."""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def api_get(client: Any, path: str, **params: Any) -> tuple[int, dict[str, Any]]:
    response = client.get(path, params=params)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {}


def check_api(steps: Steps, ids: list[int], no_history_id: int | None) -> None:
    import httpx

    with httpx.Client(base_url=API_URL, timeout=60) as client:
        for application_id in ids + ([no_history_id] if no_history_id else []):
            code, xgb = api_get(
                client,
                f"/applications/{application_id}/prediction",
                model="xgboost",
                include_explanation="true",
            )
            features = [
                f.get("feature")
                for f in (xgb.get("explanation") or {}).get("top_features", [])[:3]
            ]
            steps.record(
                f"API XGBoost {application_id}",
                code == 200 and xgb.get("status") == "available" and bool(features),
                f"probability={_p(xgb.get('probability'))} risk={xgb.get('risk_level')} "
                f"top features={features}",
            )
            code, lstm = api_get(
                client, f"/applications/{application_id}/prediction", model="lstm"
            )
            if application_id == no_history_id:
                fallback = (lstm.get("fallback") or {}).get("probability")
                ok = (
                    lstm.get("status") == "no_prediction"
                    and lstm.get("reason") == "no_installment_history"
                    and fallback is not None
                )
                detail = f"no_prediction (LSTM) reason={lstm.get('reason')} XGBoost fallback={_p(fallback)}"
            else:
                ok = (
                    lstm.get("status") == "available"
                    and lstm.get("probability") is not None
                )
                detail = f"probability={_p(lstm.get('probability'))} risk={lstm.get('risk_level')}"
            steps.record(f"API LSTM {application_id}", code == 200 and ok, detail)

        def stored() -> dict[str, Any] | None:
            _, feed = api_get(client, "/predictions", limit=500)
            found = {item.get("application_id") for item in feed.get("items", [])}
            return feed if set(ids).issubset(found) else None

        feed = wait_for(stored, timeout=60)
        steps.record(
            "API stored predictions",
            bool(feed) and feed.get("label") == LABEL,
            f"new applicants visible in GET /predictions ({(feed or {}).get('event_count')} events)"
            if feed
            else "new applicants not visible in GET /predictions within 60 s",
        )


def check_dashboard(steps: Steps, ids: list[int]) -> None:
    from streamlit.testing.v1 import AppTest

    os.environ["CREDIT_RISK_API_URL"] = API_URL
    os.environ.pop("CREDIT_RISK_ENABLE_MOCK", None)
    pages = {
        "Overview": "from dashboard.pages.overview import render_overview as render",
        "Live Predictions & Pipeline": "from dashboard.pages.live_predictions import render_live_predictions as render",
        "Model Comparison (XGBoost vs LSTM)": "from dashboard.pages.xgb_lstm_comparison import render_xgb_lstm_comparison as render",
        "XGBoost Evaluation": "from dashboard.pages.model_comparison import render_model_comparison as render",
    }
    for name, import_line in pages.items():
        app = AppTest.from_string(
            "from dashboard import data_access\n"
            "data_access.set_data_mode('api')\n"
            f"{import_line}\n"
            "render()\n",
            default_timeout=120,
        ).run()
        problems = (
            [item.value for item in app.exception]
            + [item.value for item in app.error]
            + [
                item.value
                for item in app.warning
                if "not available" in item.value.lower()
                or "unavailable" in item.value.lower()
            ]
        )
        detail = f"{len(app.metric)} metrics, {len(app.dataframe)} tables"
        if name.startswith("Live"):
            shown: set[int] = set()
            for table in app.dataframe:
                frame = table.value
                if "Application" in getattr(frame, "columns", []):
                    shown.update(int(v) for v in frame["Application"].dropna())
            new_shown = sorted(set(ids) & shown)
            detail += f"; new applicants in feed: {new_shown}"
            ok = (
                not problems
                and bool(new_shown)
                and any(LABEL in i.value for i in app.info)
            )
        else:
            ok = not problems and bool(app.metric or app.dataframe)
        steps.record(
            f"Dashboard {name}",
            ok,
            detail if not problems else f"errors: {problems[:2]}",
        )

    from dashboard import data_access

    data_access.set_data_mode("api")
    application_id = ids[0]
    record = data_access.get_application_by_id(application_id)
    xgb = data_access.get_model_prediction(
        application_id, "xgboost", include_explanation=True
    )
    lstm = data_access.get_model_prediction(
        application_id, "lstm", include_explanation=False
    )
    steps.record(
        "Dashboard Application Explorer (data layer)",
        record.application is not None
        and "TARGET" not in record.application
        and xgb.get("status") == "available"
        and lstm.get("status") in {"available", "no_prediction"},
        f"{application_id}: record without TARGET, XGBoost {_p(xgb.get('probability'))}, "
        f"LSTM {lstm.get('status')} {_p(lstm.get('probability'))}",
    )


def check_agent(steps: Steps, fresh_id: int) -> None:
    # Uses AGENT_LLM_PROVIDER (gemini or ollama) and that provider's default
    # model unless AGENT_LLM_MODEL is set.
    os.environ.setdefault("AGENT_LLM_PROVIDER", "ollama")
    from agent.eval_five import collect_sources, expected_facts, run_eval
    from agent.graph import _create_chat_model, run_agent
    from dashboard import data_access

    data_access.set_data_mode("api")
    model = _create_chat_model()
    facts = expected_facts(collect_sources(data_access))
    results = run_eval(lambda question: run_agent(question, model=model), facts)
    for result in results:
        steps.record(
            f"Agent eval '{result.question}'",
            result.passed,
            f"{result.latency_seconds:.0f}s tools={result.selected_tools} "
            f"facts found={result.facts_found} missing={result.facts_missing}",
        )
    report = next(r for r in results if r.key == "report")
    steps.record(
        "Agent report",
        "Credit Risk Intelligence Report" in report.answer and LABEL in report.answer,
        "markdown report with a simulated-streaming section",
    )
    xgb = data_access.get_model_prediction(
        fresh_id, "xgboost", include_explanation=False
    )
    state = run_agent(f"Get the prediction for application {fresh_id}.", model=model)
    expected = f"{float(xgb['probability']):.4f}"
    steps.record(
        f"Agent answers for replayed applicant {fresh_id}",
        expected in str(state.get("final_response")),
        f"expects XGBoost {expected}; tools={state.get('selected_tools')}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prove the Definition of Done end to end."
    )
    parser.add_argument("--storage", choices=("s3", "local"), default="s3")
    parser.add_argument(
        "--bucket", default=os.environ.get("CREDIT_RISK_BUCKET", DEFAULT_BUCKET)
    )
    parser.add_argument(
        "--count", type=int, default=3, help="Fresh scored test applicants to replay."
    )
    parser.add_argument("--skip-agent", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports" / "demo_e2e" / "last_run.json"
    )
    args = parser.parse_args(argv)

    from monitoring.pipeline_status import make_reader

    steps = Steps()
    env = child_env(args.storage, args.bucket)
    started = datetime.now(timezone.utc)
    print(f"{LABEL}: end-to-end demo, storage={args.storage}", flush=True)

    # 1. Preflight
    import httpx

    try:
        health = httpx.get(f"{API_URL}/health", timeout=10).json()
        steps.record(
            "Preflight API",
            health.get("status") == "ok",
            f"{API_URL} model_loaded={health.get('model_loaded')}",
        )
    except Exception as error:
        steps.record(
            "Preflight API", False, f"{type(error).__name__}: start uvicorn first"
        )
    dlq_before = dlq_messages()
    steps.record(
        "Preflight Redpanda",
        dlq_before is not None,
        "localhost:19092 reachable"
        if dlq_before is not None
        else "start it: docker start redpanda",
    )
    reader = make_reader(args.storage, bucket=args.bucket, base_dir=LOCAL_LAKE)
    try:
        before = lake_counts(reader)
        steps.record(
            "Preflight storage", True, f"{args.storage} counts before: {before}"
        )
    except Exception as error:
        steps.record("Preflight storage", False, f"{type(error).__name__}: {error}")
    if not steps.ok:
        return finish(steps, args.out, started)

    # 2. Fresh applicants
    ids, no_history_id = pick_applicants(reader.list_keys(), args.count)
    replay = ids + ([no_history_id] if no_history_id else [])
    steps.record(
        "Pick fresh test applicants",
        len(ids) == args.count and no_history_id is not None,
        f"scored by both models: {ids}; no installment history: {no_history_id}",
    )

    # 3-4. Replay through Kafka and consume
    with tempfile.TemporaryDirectory() as tmp:
        ids_file = Path(tmp) / "ids.csv"
        ids_file.write_text(
            "SK_ID_CURR\n" + "\n".join(map(str, replay)) + "\n", encoding="utf-8"
        )
        produced = summary_counts(
            run_module(
                "ingestion.kafka_producer",
                [
                    "--csv",
                    str(CSV_PATH),
                    "--ids-file",
                    str(ids_file),
                    "--limit",
                    str(len(replay)),
                    "--invalid-count",
                    "1",
                ],
                env,
            )
        )
    steps.record(
        "Replay through Kafka",
        produced.get("sent") == len(replay) + 1,
        f"producer {produced}",
    )
    # No --max-messages: drain the topic until it is idle for 15 s, so an
    # unconsumed message left by an earlier run cannot crowd out the new ones.
    consumed = summary_counts(
        run_module(
            "ingestion.kafka_consumer",
            ["--storage", args.storage, "--timeout", "15"],
            env,
        )
    )
    steps.record(
        "Consumer validation",
        consumed.get("valid", 0) >= len(replay)
        and consumed.get("rejected", 0) >= 1
        and consumed.get("failed", 1) == 0,
        f"consumer {consumed}",
    )

    # 5. Lambda / local runner
    if args.storage == "local":
        from lambda_processing.local_runner import process_local_lake

        process_local_lake(LOCAL_LAKE)
    after_lambda = wait_for(
        lambda: (
            lambda c: c if c["processed"] >= before["processed"] + len(replay) else None
        )(lake_counts(reader)),
        timeout=240,
    )
    after_lambda = after_lambda or lake_counts(reader)
    steps.record(
        "raw/ -> processed/ (Lambda)"
        if args.storage == "s3"
        else "raw/ -> processed/ (local runner)",
        after_lambda["raw"] - before["raw"] == len(replay)
        and after_lambda["processed"] - before["processed"] == len(replay),
        f"raw +{after_lambda['raw'] - before['raw']}, processed +{after_lambda['processed'] - before['processed']}",
    )
    dlq_after = dlq_messages()
    steps.record(
        "Invalid event -> rejected/ + DLQ",
        after_lambda["rejected"] - before["rejected"] == 1
        and dlq_after is not None
        and dlq_after - dlq_before == 1,
        f"rejected +{after_lambda['rejected'] - before['rejected']}, DLQ messages +{(dlq_after or 0) - dlq_before}",
    )

    # 6. Scorer (twice: idempotent)
    first = summary_counts(
        run_module("inference.prediction_scorer", ["--storage", args.storage], env)
    )
    second = summary_counts(
        run_module("inference.prediction_scorer", ["--storage", args.storage], env)
    )
    after = lake_counts(reader)
    steps.record(
        "processed/ -> stored predictions",
        first.get("scored", 0) >= len(replay)
        and after["predictions"] - before["predictions"] == first.get("scored")
        and first.get("failed") == 0,
        f"first run {first}; predictions +{after['predictions'] - before['predictions']}",
    )
    steps.record(
        "Scorer is idempotent", second.get("scored") == 0, f"second run {second}"
    )

    # 7-9. API, dashboard, agent
    check_api(steps, ids, no_history_id)
    check_dashboard(steps, ids)
    if args.skip_agent:
        print("[SKIP] Agent checks (--skip-agent)")
    else:
        check_agent(steps, ids[0])
    return finish(steps, args.out, started)


def finish(steps: Steps, out: Path, started: datetime) -> int:
    passed = sum(row["ok"] for row in steps.rows)
    print(
        f"\n{passed}/{len(steps.rows)} checks passed -> {'DONE' if steps.ok else 'NOT DONE'}"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "label": LABEL,
                "started_at": started.isoformat(timespec="seconds"),
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "passed": passed,
                "total": len(steps.rows),
                "steps": steps.rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    shown = out.resolve()
    print(
        f"Evidence: {shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown}"
    )
    return 0 if steps.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
