from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

BOOTSTRAP_METRIC_NAMES = (
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "precision_at_50pct_recall",
    "recall_at_top_10pct",
    "brier_score",
)


def _as_array(values) -> np.ndarray:
    return np.asarray(values)


def _has_both_classes(y_true: np.ndarray) -> bool:
    return len(np.unique(y_true)) == 2


def _safe_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _class_counts(y_true: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(y_true, return_counts=True)
    result = {"0": 0, "1": 0}
    for value, count in zip(values, counts, strict=True):
        result[str(int(value))] = int(count)
    return result


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "labels": [0, 1],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def precision_at_50pct_recall(
    y_true: np.ndarray, probability: np.ndarray, target_recall: float = 0.5
) -> float:
    y = _as_array(y_true)
    scores = _as_array(probability)
    positives = int(y.sum())
    if positives == 0 or len(y) == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = np.flatnonzero(recall >= target_recall)
    if len(eligible) == 0:
        return 0.0
    return float(np.max(precision[eligible]))


def recall_at_top_10pct(
    y_true: np.ndarray, probability: np.ndarray, fraction: float = 0.10
) -> float:
    y = _as_array(y_true)
    scores = _as_array(probability)
    positives = int(y.sum())
    if positives == 0 or len(y) == 0:
        return 0.0
    top_n = max(1, math.ceil(len(y) * fraction))
    order = np.argsort(-scores, kind="mergesort")[:top_n]
    return float(y[order].sum() / positives)


def compute_decision_metrics(
    y_true, prediction, threshold: float | None = None
) -> dict[str, object]:
    y = _as_array(y_true).astype(int)
    predicted = _as_array(prediction).astype(int)
    counts = _class_counts(y)
    matrix = _confusion(y, predicted)
    metrics: dict[str, object] = {
        "threshold": threshold,
        "n_samples": int(len(y)),
        "class_counts": counts,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix": matrix,
        "predicted_positive_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "observed_positive_rate": float(y.mean()) if len(y) else 0.0,
    }
    return metrics


def compute_metrics(
    y_true,
    probability=None,
    prediction=None,
    threshold: float | None = None,
) -> dict[str, object]:
    y = _as_array(y_true).astype(int)
    if prediction is None:
        if probability is None or threshold is None:
            raise ValueError("prediction or probability with threshold is required")
        predicted = (_as_array(probability) >= threshold).astype(int)
    else:
        predicted = _as_array(prediction).astype(int)

    metrics = compute_decision_metrics(y, predicted, threshold)
    if probability is None:
        metrics.update(
            {
                "roc_auc": None,
                "pr_auc": None,
                "precision_at_50pct_recall": None,
                "recall_at_top_10pct": None,
                "brier_score": None,
            }
        )
        return metrics

    scores = _as_array(probability).astype(float)
    both_classes = _has_both_classes(y)
    metrics.update(
        {
            "roc_auc": (
                _safe_float(roc_auc_score(y, scores)) if both_classes else None
            ),
            "pr_auc": (
                _safe_float(average_precision_score(y, scores))
                if both_classes
                else None
            ),
            "precision_at_50pct_recall": (
                _safe_float(precision_at_50pct_recall(y, scores))
                if both_classes
                else None
            ),
            "recall_at_top_10pct": (
                _safe_float(recall_at_top_10pct(y, scores))
                if both_classes
                else None
            ),
            "brier_score": _safe_float(brier_score_loss(y, scores)),
        }
    )
    return metrics


def reliability_curve(y_true, probability, n_bins: int = 10) -> list[dict[str, object]]:
    y = _as_array(y_true).astype(int)
    scores = _as_array(probability).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.minimum(np.digitize(scores, edges[1:-1]), n_bins - 1)
    result: list[dict[str, object]] = []
    for index in range(n_bins):
        selected = indices == index
        count = int(selected.sum())
        if count == 0:
            result.append(
                {
                    "bin": index + 1,
                    "bin_min": float(edges[index]),
                    "bin_max": float(edges[index + 1]),
                    "n_samples": 0,
                    "mean_probability": None,
                    "observed_positive_rate": None,
                    "gap": None,
                }
            )
            continue
        mean_probability = float(scores[selected].mean())
        observed_rate = float(y[selected].mean())
        result.append(
            {
                "bin": index + 1,
                "bin_min": float(edges[index]),
                "bin_max": float(edges[index + 1]),
                "n_samples": count,
                "mean_probability": mean_probability,
                "observed_positive_rate": observed_rate,
                "gap": observed_rate - mean_probability,
            }
        )
    return result


def metric_function(
    y_true, probability, prediction, threshold: float | None = None
) -> dict[str, object]:
    return compute_metrics(y_true, probability, prediction, threshold)
