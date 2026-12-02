"""Build the public XGBoost-vs-LSTM comparison payload from the saved artifact.

Source: ``models/comparison_v1/comparison_results.json`` (written by
``evaluation/comparison.py``). Nothing here recomputes or invents a metric; it
selects fields and states which model is better per bootstrap result.
Local file paths and sanity-check internals are not exposed.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

PRIMARY_POPULATION = "history_only"
HEADLINE_METRICS: tuple[str, ...] = ("roc_auc", "pr_auc", "precision", "recall", "f1")
EXTRA_METRICS: tuple[str, ...] = (
    "precision_at_50pct_recall",
    "recall_at_top_10pct",
    "brier_score",
)
LOWER_IS_BETTER = {"brier_score"}
MODEL_FIELDS: tuple[str, ...] = (
    "model_name",
    "model_version",
    "threshold",
    "training_date",
    "n_samples",
    "class_counts",
    "predicted_positive_rate",
    "observed_positive_rate",
    "confusion_matrix",
    "n_scored",
    "n_missing_predictions",
    "coverage",
    "missing_prediction_policy",
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _model_block(raw: Mapping[str, Any]) -> dict[str, Any]:
    block: dict[str, Any] = {}
    for key in MODEL_FIELDS:
        if key in raw:
            block[key] = raw[key]
    if "threshold" in block and _number(block["threshold"]) is not None:
        block["threshold"] = round(float(block["threshold"]), 6)
    metrics: dict[str, float | None] = {}
    for key in (*HEADLINE_METRICS, *EXTRA_METRICS):
        if key in raw:
            metrics[key] = _number(raw.get(key))
    block["metrics"] = metrics
    return block


def _bootstrap(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    metrics = raw.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    rows: list[dict[str, Any]] = []
    for metric, values in metrics.items():
        if not isinstance(values, Mapping):
            continue
        xgb = values.get("XGBoost") or {}
        lstm = values.get("LSTM") or {}
        diff = values.get("XGBoost_minus_LSTM") or {}
        diff_point = _number(diff.get("point"))
        better = None
        if diff_point is not None and diff_point != 0:
            xgb_better = diff_point > 0
            if metric in LOWER_IS_BETTER:
                xgb_better = not xgb_better
            better = "XGBoost" if xgb_better else "LSTM"
        rows.append(
            {
                "metric": metric,
                "xgboost": _number(xgb.get("point")),
                "xgboost_ci": [_number(xgb.get("ci_low")), _number(xgb.get("ci_high"))],
                "lstm": _number(lstm.get("point")),
                "lstm_ci": [_number(lstm.get("ci_low")), _number(lstm.get("ci_high"))],
                "difference_xgboost_minus_lstm": diff_point,
                "difference_ci": [_number(diff.get("ci_low")), _number(diff.get("ci_high"))],
                "significant": bool(diff.get("significant")) if "significant" in diff else None,
                "better_model": better,
                "lower_is_better": metric in LOWER_IS_BETTER,
            }
        )
    return {
        "population": raw.get("population"),
        "n_samples": raw.get("n_samples"),
        "n_resamples": raw.get("n_resamples"),
        "seed": raw.get("seed"),
        "method": raw.get("method"),
        "metrics": rows,
    }


def build_comparison_payload(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe, path-free view of the comparison artifact."""
    metrics_by_population: dict[str, Any] = {}
    raw_metrics = artifact.get("metrics")
    if isinstance(raw_metrics, Mapping):
        for population, payload in raw_metrics.items():
            if not isinstance(payload, Mapping):
                continue
            models = payload.get("models")
            metrics_by_population[str(population)] = {
                "population": payload.get("population"),
                "models": {
                    str(name): _model_block(values)
                    for name, values in (models or {}).items()
                    if isinstance(values, Mapping)
                },
            }

    bootstrap = _bootstrap(artifact.get("bootstrap"))
    wins = None
    if bootstrap is not None:
        winners = [row["better_model"] for row in bootstrap["metrics"]]
        wins = {
            "XGBoost": winners.count("XGBoost"),
            "LSTM": winners.count("LSTM"),
            "total": len(winners),
            "all_significant": all(
                row["significant"] for row in bootstrap["metrics"]
            ),
        }

    models = artifact.get("models") or {}
    return {
        "status": "available",
        "source": "comparison_results.json",
        "artifact_version": artifact.get("artifact_version"),
        "generated_at": artifact.get("generated_at"),
        "seed": artifact.get("seed"),
        "target": artifact.get("target"),
        "split_protocol": artifact.get("split_protocol"),
        "primary_population": PRIMARY_POPULATION,
        "populations": artifact.get("populations"),
        "models": {
            str(name): {
                key: value
                for key, value in (values or {}).items()
                if key in {"model_name", "model_version", "model_hash", "threshold", "training_date"}
            }
            for name, values in models.items()
            if isinstance(values, Mapping)
        },
        "metrics": metrics_by_population,
        "bootstrap": bootstrap,
        "bootstrap_wins": wins,
        "metric_definitions": artifact.get("metric_definitions"),
        "limitations": list(artifact.get("limitations") or []),
        "future_work": list(artifact.get("future_work") or []),
        "protocol": {
            key: value
            for key, value in (artifact.get("protocol") or {}).items()
            if key
            in {
                "method",
                "decision_thresholds",
                "test_threshold_fitted",
                "all_population_lstm_policy",
                "score_calibration_note",
            }
        },
    }
