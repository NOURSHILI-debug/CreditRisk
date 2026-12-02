"""Helpers of scripts/demo_e2e.py (the live run itself needs Kafka, AWS and Ollama)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from ingestion.kafka_producer import DeliveryTracker, _event_id, produce_invalid_events

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "demo_e2e.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("demo_e2e", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = _load_script()


class _RecordingProducer:
    def __init__(self) -> None:
        self.values: list[dict] = []

    def produce(self, topic, key, value, on_delivery):
        self.values.append(json.loads(value))

    def poll(self, _timeout):
        return 0

    def flush(self):
        return 0


def test_summary_counts_reads_the_last_summary_line() -> None:
    output = "INFO starting\nSummary: read=5, valid=4, rejected=1, failed=0\n"
    assert demo.summary_counts(output) == {"read": 5, "valid": 4, "rejected": 1, "failed": 0}
    assert demo.summary_counts("no summary here") == {}


def test_invalid_demo_id_matches_the_producer() -> None:
    producer = _RecordingProducer()
    row = {"SK_ID_CURR": 100002}
    produce_invalid_events([row], producer, "topic", DeliveryTracker())
    assert producer.values[0]["event_id"] == demo._invalid_demo_id(100002)
    assert demo._invalid_demo_id(100002) != _event_id(100002)


def test_steps_report_failure_when_any_check_fails(tmp_path, capsys) -> None:
    steps = demo.Steps()
    steps.record("first", True, "ok")
    steps.record("second", False, "missing")
    out = tmp_path / "run.json"
    assert demo.finish(steps, out, demo.datetime.now(demo.timezone.utc)) == 1
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert (evidence["passed"], evidence["total"]) == (1, 2)
    assert evidence["label"] == "Simulated streaming (historical replay)"
    assert "1/2 checks passed -> NOT DONE" in capsys.readouterr().out
