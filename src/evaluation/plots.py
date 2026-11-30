from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation.metrics import reliability_curve


def _finish(path, figure, title: str, xlabel: str, ylabel: str) -> None:
    figure.set_size_inches(7.2, 5.2)
    figure.suptitle(title)
    axes = figure.axes[0]
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid(True, alpha=0.25)
    axes.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_roc(y_true, scores_by_model: dict[str, np.ndarray], path) -> None:
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    for model_name, probability in scores_by_model.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probability)
        axes.plot(false_positive_rate, true_positive_rate, linewidth=1.8, label=model_name)
    _finish(path, figure, "ROC on history-only test applicants", "False positive rate", "True positive rate")


def plot_precision_recall(y_true, scores_by_model: dict[str, np.ndarray], path) -> None:
    figure, axes = plt.subplots()
    positive_rate = float(np.mean(y_true))
    axes.axhline(positive_rate, color="0.6", linestyle="--", linewidth=1)
    for model_name, probability in scores_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, probability)
        axes.plot(recall, precision, linewidth=1.8, label=model_name)
    _finish(path, figure, "Precision-recall on history-only test applicants", "Recall", "Precision")


def plot_reliability(reliability_by_model: dict[str, list[dict[str, object]]], path) -> None:
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    for model_name, bins in reliability_by_model.items():
        x_values: list[float] = []
        y_values: list[float] = []
        for row in bins:
            if row["mean_probability"] is None or row["observed_positive_rate"] is None:
                continue
            x_values.append(float(row["mean_probability"]))
            y_values.append(float(row["observed_positive_rate"]))
        axes.plot(x_values, y_values, marker="o", linewidth=1.4, label=model_name)
    _finish(path, figure, "Reliability on history-only test applicants", "Mean score in bin", "Observed positive rate")
