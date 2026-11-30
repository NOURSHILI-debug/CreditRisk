from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from evaluation.comparison import id_check, paired_bootstrap
from evaluation.evaluate_models import REQUIRED_DEFINITIONS, build_comparison
from evaluation.metrics import compute_metrics


def _write_json(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_compute_metrics_layout() -> None:
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.4, 0.6, 0.9])
    prediction = (probability >= 0.5).astype(int)
    metrics = compute_metrics(y, probability, prediction, 0.5)

    required = {
        "threshold",
        "n_samples",
        "class_counts",
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
        "predicted_positive_rate",
        "observed_positive_rate",
        "precision_at_50pct_recall",
        "recall_at_top_10pct",
        "brier_score",
    }
    assert required.issubset(metrics)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["brier_score"] == pytest.approx(0.085)
    assert metrics["precision_at_50pct_recall"] == pytest.approx(1.0)
    assert metrics["recall_at_top_10pct"] == pytest.approx(0.5)
    matrix = metrics["confusion_matrix"]
    assert matrix["tn"] + matrix["fp"] + matrix["fn"] + matrix["tp"] == 4


def test_id_check_subset_counts() -> None:
    reference = pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4, 5]})
    candidate = pd.DataFrame({"SK_ID_CURR": [2, 4, 6]})
    result = id_check(reference, candidate)

    assert result["reference_n"] == 5
    assert result["candidate_n"] == 3
    assert result["common_n"] == 2
    assert result["candidate_not_in_reference_n"] == 1
    assert result["reference_not_in_candidate_n"] == 3
    assert result["candidate_is_subset_of_reference"] is False


def test_paired_bootstrap_uses_same_indices_and_is_reproducible() -> None:
    n = 12
    probability = np.arange(n, dtype=float)
    y = np.zeros(n, dtype=int)
    prediction = np.zeros(n, dtype=int)
    left = {
        "model_name": "XGBoost",
        "y_true": y,
        "probability": probability,
        "prediction": prediction,
        "threshold": 0.5,
    }
    right = {
        "model_name": "LSTM",
        "y_true": y,
        "probability": probability.copy(),
        "prediction": prediction.copy(),
        "threshold": 0.5,
    }
    captured: list[list[float]] = []

    def metric_fn(metric_y, metric_probability, metric_prediction, threshold):
        captured.append(metric_probability.tolist())
        return {"roc_auc": float(metric_probability[0])}

    first = paired_bootstrap(
        left,
        right,
        4,
        42,
        ("roc_auc",),
        metric_fn,
    )
    captured_first = list(captured)
    captured.clear()
    second = paired_bootstrap(
        left,
        right,
        4,
        42,
        ("roc_auc",),
        metric_fn,
    )
    captured_second = list(captured)

    assert first == second
    assert len(captured_first) == 10
    for index in range(0, 8, 2):
        assert captured_first[index] == captured_first[index + 1]
        assert captured_second[index] == captured_second[index + 1]


def test_build_comparison_reports_missing_lstm_predictions(tmp_path) -> None:
    xgb_dir = tmp_path / "xgb"
    lstm_dir = tmp_path / "lstm"
    output_dir = tmp_path / "comparison"
    xgb_dir.mkdir()
    lstm_dir.mkdir()

    xgb_rows = []
    lstm_rows = []
    for index in range(1, 13):
        y_true = index % 2
        probability = 0.1 if y_true == 0 else 0.9
        row = {
            "SK_ID_CURR": index,
            "y_true": y_true,
            "probability": probability,
            "prediction": int(probability >= 0.5),
        }
        xgb_rows.append(row)
        if index <= 10:
            lstm_rows.append(row)

    xgb_csv = xgb_dir / "test_predictions.csv"
    lstm_csv = lstm_dir / "test_predictions.csv"
    pd.DataFrame(xgb_rows).to_csv(xgb_csv, index=False)
    pd.DataFrame(lstm_rows).to_csv(lstm_csv, index=False)

    def evaluation_payload(model_name: str, csv_path, n_samples: int) -> dict:
        return {
            "artifact_version": "1.0",
            "model_name": model_name,
            "model_version": "test-version",
            "model_hash": "hash-" + model_name,
            "threshold": 0.5,
            "target": {"name": "TARGET", "positive_class": 1},
            "seed": 42,
            "split_protocol": {"method": "test"},
            "metrics": {"test": {"n_samples": n_samples}},
            "metric_definitions": {
                name: "test definition" for name in REQUIRED_DEFINITIONS
            },
            "artifacts": {
                "test_predictions": {
                    "sha256": _sha256(csv_path),
                    "size_bytes": csv_path.stat().st_size,
                }
            },
        }

    xgb_eval = xgb_dir / "evaluation_results.json"
    lstm_eval = lstm_dir / "evaluation_results.json"
    _write_json(
        xgb_eval, evaluation_payload("XGBoost", xgb_csv, len(xgb_rows))
    )
    _write_json(
        lstm_eval, evaluation_payload("LSTM", lstm_csv, len(lstm_rows))
    )

    result = build_comparison(
        xgb_csv,
        lstm_csv,
        xgb_eval,
        lstm_eval,
        output_dir,
        n_resamples=4,
        seed=42,
    )

    checks = {key: value["passed"] for key, value in result["sanity_checks"].items()}
    assert all(checks.values())

    all_lstm = result["metrics"]["all_test_applicants"]["models"]["LSTM"]
    assert all_lstm["n_missing_predictions"] == 2
    assert all_lstm["roc_auc"] is None
    assert all_lstm["pr_auc"] is None
    assert all_lstm["n_samples"] == 12
    assert all_lstm["class_counts"] == {"0": 6, "1": 6}
    assert all_lstm["population_n_samples"] == 12
    confusion = all_lstm["confusion_matrix"]
    assert (
        confusion["tn"] + confusion["fp"] + confusion["fn"] + confusion["tp"] == 12
    )
    assert all_lstm["scored_only_metrics"]["roc_auc"] == pytest.approx(1.0)
    assert (output_dir / "plots" / "roc_history.png").exists()
