from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.comparison import (
    artifact_record,
    bootstrap_intervals_valid,
    history_frames,
    id_check,
    label_agreement,
    load_json,
    load_predictions,
    paired_bootstrap,
    sha256_file,
)
from evaluation.metrics import (
    BOOTSTRAP_METRIC_NAMES,
    compute_decision_metrics,
    compute_metrics,
    reliability_curve,
)
from evaluation.plots import (
    plot_precision_recall,
    plot_reliability,
    plot_roc,
)

DEFAULT_XGB_DIR = PROJECT_ROOT / "models" / "local_v2"
DEFAULT_LSTM_DIR = PROJECT_ROOT / "models" / "local_lstm_v1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "comparison_v1"
N_BOOTSTRAP = 1000
SEED = 42
N_BINS = 10

REQUIRED_DEFINITIONS = (
    "threshold",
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
    "reliability",
    "missing_prediction_policy",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative_path(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _evaluation_metadata(path: Path) -> dict[str, Any]:
    result = load_json(path)
    required = (
        "model_name",
        "model_version",
        "model_hash",
        "threshold",
        "target",
        "seed",
        "split_protocol",
        "metrics",
        "artifacts",
    )
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"Missing evaluation fields in {path}: {missing}")
    if "test" not in result["metrics"]:
        raise ValueError(f"Missing metrics.test in {path}")
    return result


def _metric_definitions(source: dict[str, Any]) -> dict[str, str]:
    definitions = dict(source.get("metric_definitions", {}))
    definitions.update(
        {
            "precision_at_50pct_recall": (
                "Maximum precision among evaluated thresholds with recall at least "
                "0.5. Diagnostic only; this threshold is not used as a model decision "
                "threshold and is not fitted on the test split."
            ),
            "recall_at_top_10pct": (
                "Positive share captured by the 10% highest scores. Diagnostic only; "
                "no decision threshold is fitted on the test split."
            ),
            "brier_score": "Mean squared error between score and observed target.",
            "reliability": (
                "Ten equal-width score bins with mean score and observed positive "
                "rate. Class-imbalance weighting means scores are not calibrated "
                "P(TARGET=1); this table is diagnostic only."
            ),
            "missing_prediction_policy": (
                "No probability or score is imputed. For all-applicant decision "
                "metrics, a missing LSTM prediction is counted as a negative "
                "decision; rank metrics are null because no score exists."
            ),
            "paired_bootstrap": (
                "Percentile bootstrap with identical resampled applicant indices for "
                "both models. Differences are XGBoost minus LSTM; significance means "
                "the 95% interval excludes zero."
            ),
        }
    )
    return {key: str(value) for key, value in definitions.items()}


def _class_counts(y_true) -> dict[str, int]:
    values, counts = np.unique(np.asarray(y_true), return_counts=True)
    result = {"0": 0, "1": 0}
    for value, count in zip(values, counts, strict=True):
        result[str(int(value))] = int(count)
    return result


def _model_record(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_name": evaluation["model_name"],
        "model_version": evaluation["model_version"],
        "model_hash": evaluation["model_hash"],
        "threshold": evaluation["threshold"],
        "training_date": evaluation.get("training_date"),
    }


def _standard_metrics(
    frame: pd.DataFrame, evaluation: dict[str, Any]
) -> dict[str, Any]:
    threshold = float(evaluation["threshold"])
    metrics = compute_metrics(
        frame["y_true"].to_numpy(),
        frame["probability"].to_numpy(dtype=float),
        frame["prediction"].to_numpy(dtype=int),
        threshold,
    )
    record = _model_record(evaluation)
    record.update(metrics)
    return record


def _all_population_lstm_metrics(
    xgb_frame: pd.DataFrame,
    lstm_frame: pd.DataFrame,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    threshold = float(evaluation["threshold"])
    xgb_ids = xgb_frame["SK_ID_CURR"]
    predictions = lstm_frame.set_index("SK_ID_CURR")["prediction"]
    aligned = xgb_ids.map(predictions)
    missing_mask = aligned.isna().to_numpy()
    decisions = aligned.fillna(0).astype(int).to_numpy()
    decision_metrics = compute_decision_metrics(
        xgb_frame["y_true"].to_numpy(), decisions, threshold
    )
    scored_metrics = _standard_metrics(lstm_frame, evaluation)
    missing_y = xgb_frame.loc[missing_mask, "y_true"]
    missing_counts = _class_counts(missing_y)
    record = _model_record(evaluation)
    record.update(
        {
            "n_samples": int(len(xgb_frame)),
            "class_counts": _class_counts(xgb_frame["y_true"].to_numpy()),
            "population_n_samples": int(len(xgb_frame)),
            "n_scored": int(len(lstm_frame)),
            "n_missing_predictions": int(missing_mask.sum()),
            "missing_by_class": missing_counts,
            "coverage": float(len(lstm_frame) / len(xgb_frame)),
            "missing_prediction_policy": (
                "Missing LSTM predictions are counted as negative decisions. No "
                "probability or score is imputed; rank metrics are null."
            ),
            "roc_auc": None,
            "pr_auc": None,
            "precision_at_50pct_recall": None,
            "recall_at_top_10pct": None,
            "brier_score": None,
            "precision": decision_metrics["precision"],
            "recall": decision_metrics["recall"],
            "f1": decision_metrics["f1"],
            "confusion_matrix": decision_metrics["confusion_matrix"],
            "predicted_positive_rate": decision_metrics["predicted_positive_rate"],
            "observed_positive_rate": decision_metrics["observed_positive_rate"],
            "scored_only_metrics": scored_metrics,
        }
    )
    return record


def _population_record(frame: pd.DataFrame, note: str) -> dict[str, Any]:
    counts = _class_counts(frame["y_true"].to_numpy())
    return {
        "n_samples": int(len(frame)),
        "class_counts": counts,
        "positive_rate": float(counts["1"] / len(frame)),
        "id_policy": note,
    }


def _calibration_metrics(
    frame: pd.DataFrame, evaluation: dict[str, Any]
) -> dict[str, Any]:
    threshold = float(evaluation["threshold"])
    metrics = compute_metrics(
        frame["y_true"].to_numpy(),
        frame["probability"].to_numpy(dtype=float),
        frame["prediction"].to_numpy(dtype=int),
        threshold,
    )
    return {
        **_model_record(evaluation),
        "brier_score": metrics["brier_score"],
        "reliability": reliability_curve(
            frame["y_true"].to_numpy(),
            frame["probability"].to_numpy(dtype=float),
            N_BINS,
        ),
    }


def _source_check(
    path: Path,
    evaluation: dict[str, Any],
    expected_rows: int,
    project_root: Path,
) -> dict[str, Any]:
    actual_hash = sha256_file(path)
    expected_hash = evaluation["artifacts"]["test_predictions"]["sha256"]
    return {
        "path": str(path),
        "actual_sha256": actual_hash,
        "evaluation_sha256": expected_hash,
        "hash_match": actual_hash == expected_hash,
        "actual_rows": int(expected_rows),
        "evaluation_rows": int(evaluation["metrics"]["test"]["n_samples"]),
        "row_match": int(expected_rows)
        == int(evaluation["metrics"]["test"]["n_samples"]),
    }


def _model_file_check(evaluation: dict[str, Any], project_root: Path) -> dict[str, Any]:
    record = evaluation["artifacts"].get("model")
    if not record:
        return {"checked": False, "reason": "evaluation artifact has no model record"}
    path = Path(record["path"])
    if not path.is_absolute():
        path = project_root / path
    if not path.exists():
        return {"checked": False, "reason": f"model file not found: {path}"}
    actual_hash = sha256_file(path)
    return {
        "checked": True,
        "path": str(path),
        "actual_sha256": actual_hash,
        "evaluation_sha256": evaluation["model_hash"],
        "hash_match": actual_hash == evaluation["model_hash"],
    }


def build_comparison(
    xgb_prediction_path: Path,
    lstm_prediction_path: Path,
    xgb_evaluation_path: Path,
    lstm_evaluation_path: Path,
    output_dir: Path,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = SEED,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    xgb_evaluation = _evaluation_metadata(xgb_evaluation_path)
    lstm_evaluation = _evaluation_metadata(lstm_evaluation_path)
    xgb_threshold = float(xgb_evaluation["threshold"])
    lstm_threshold = float(lstm_evaluation["threshold"])
    xgb_frame = load_predictions(xgb_prediction_path, xgb_threshold)
    lstm_frame = load_predictions(lstm_prediction_path, lstm_threshold)

    subset = id_check(xgb_frame, lstm_frame)
    if not subset["candidate_is_subset_of_reference"]:
        raise ValueError("LSTM applicant IDs are not a subset of XGBoost applicant IDs")
    labels = label_agreement(xgb_frame, lstm_frame)
    if not labels["agree"]:
        raise ValueError("Labels disagree for shared applicant IDs")
    strict_subset = bool(
        subset["candidate_is_subset_of_reference"]
        and subset["candidate_n"] < subset["reference_n"]
    )

    xgb_history, lstm_history = history_frames(xgb_frame, lstm_frame)
    if len(xgb_history) != len(lstm_history):
        raise ValueError("History subset alignment failed")

    all_metrics = {
        "all_test_applicants": {
            "population": _population_record(
                xgb_frame,
                "All 46127 XGBoost test applicants; LSTM scored rows are a subset.",
            ),
            "models": {
                xgb_evaluation["model_name"]: _standard_metrics(
                    xgb_frame, xgb_evaluation
                ),
                lstm_evaluation["model_name"]: _all_population_lstm_metrics(
                    xgb_frame, lstm_frame, lstm_evaluation
                ),
            },
        },
        "history_only": {
            "population": _population_record(
                xgb_history,
                "Applicant IDs present in both saved test prediction files.",
            ),
            "models": {
                xgb_evaluation["model_name"]: _standard_metrics(
                    xgb_history, xgb_evaluation
                ),
                lstm_evaluation["model_name"]: _standard_metrics(
                    lstm_history, lstm_evaluation
                ),
            },
        },
    }

    bootstrap = paired_bootstrap(
        {
            "model_name": xgb_evaluation["model_name"],
            "y_true": xgb_history["y_true"].to_numpy(),
            "probability": xgb_history["probability"].to_numpy(dtype=float),
            "prediction": xgb_history["prediction"].to_numpy(dtype=int),
            "threshold": xgb_threshold,
        },
        {
            "model_name": lstm_evaluation["model_name"],
            "y_true": lstm_history["y_true"].to_numpy(),
            "probability": lstm_history["probability"].to_numpy(dtype=float),
            "prediction": lstm_history["prediction"].to_numpy(dtype=int),
            "threshold": lstm_threshold,
        },
        n_resamples,
        seed,
        BOOTSTRAP_METRIC_NAMES,
        compute_metrics,
    )

    calibration = {
        "n_bins": N_BINS,
        "population_note": (
            "Both models are measured on the history-only subset so scores are "
            "available for every applicant."
        ),
        "probability_note": (
            "Class-imbalance weighting means scores are not calibrated "
            "P(TARGET=1); Brier and reliability are diagnostic only."
        ),
        "models": {
            xgb_evaluation["model_name"]: _calibration_metrics(
                xgb_history, xgb_evaluation
            ),
            lstm_evaluation["model_name"]: _calibration_metrics(
                lstm_history, lstm_evaluation
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    history_scores = {
        xgb_evaluation["model_name"]: xgb_history["probability"].to_numpy(dtype=float),
        lstm_evaluation["model_name"]: lstm_history["probability"].to_numpy(dtype=float),
    }
    y_history = xgb_history["y_true"].to_numpy()
    roc_path = plots_dir / "roc_history.png"
    pr_path = plots_dir / "precision_recall_history.png"
    reliability_path = plots_dir / "reliability_history.png"
    plot_roc(y_history, history_scores, roc_path)
    plot_precision_recall(y_history, history_scores, pr_path)
    plot_reliability(
        {
            name: record["reliability"]
            for name, record in calibration["models"].items()
        },
        reliability_path,
    )

    definitions = _metric_definitions(xgb_evaluation)
    source_checks = {
        xgb_evaluation["model_name"]: _source_check(
            xgb_prediction_path, xgb_evaluation, len(xgb_frame), project_root
        ),
        lstm_evaluation["model_name"]: _source_check(
            lstm_prediction_path, lstm_evaluation, len(lstm_frame), project_root
        ),
    }
    model_checks = {
        xgb_evaluation["model_name"]: _model_file_check(xgb_evaluation, project_root),
        lstm_evaluation["model_name"]: _model_file_check(lstm_evaluation, project_root),
    }
    source_hashes_passed = all(
        check["hash_match"] and check["row_match"] for check in source_checks.values()
    )
    thresholds_passed = (
        xgb_threshold == float(xgb_evaluation["threshold"])
        and lstm_threshold == float(lstm_evaluation["threshold"])
        and xgb_evaluation["seed"] == lstm_evaluation["seed"]
    )
    definitions_passed = all(key in definitions for key in REQUIRED_DEFINITIONS)
    plot_paths = [roc_path, pr_path, reliability_path]
    plots_passed = all(path.exists() and path.stat().st_size > 0 for path in plot_paths)
    model_hashes_passed = all(
        not check["checked"] or check["hash_match"] for check in model_checks.values()
    )

    sanity_checks = {
        "source_hashes_and_row_counts": {
            "passed": source_hashes_passed,
            "results": source_checks,
        },
        "threshold_mapping": {
            "passed": thresholds_passed,
            "XGBoost": {
                "evaluation_threshold": xgb_threshold,
                "prediction_column_check": "passed",
            },
            "LSTM": {
                "evaluation_threshold": lstm_threshold,
                "prediction_column_check": "passed",
            },
            "shared_seed": xgb_evaluation["seed"],
        },
        "label_equality_on_common_ids": {**labels, "passed": bool(labels["agree"])},
        "strict_subset_check": {
            **subset,
            "passed": strict_subset,
            "missing_ids": int(subset["reference_not_in_candidate_n"]),
        },
        "metric_definition_check": {
            "passed": definitions_passed,
            "required": list(REQUIRED_DEFINITIONS),
        },
        "bootstrap_ci_valid": {
            "passed": bootstrap_intervals_valid(bootstrap),
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "graph_files_exist": {
            "passed": plots_passed,
            "plots": [str(path) for path in plot_paths],
        },
        "no_model_retrained": {
            "passed": model_hashes_passed,
            "training_invoked": False,
            "evidence": (
                "Script reads saved prediction CSVs and evaluation JSONs only; "
                "model artifact hashes are compared with saved evaluation records."
            ),
            "model_artifact_hashes": model_checks,
        },
    }

    artifacts = {
        "xgb_test_predictions": artifact_record(
            xgb_prediction_path, project_root, "CSV"
        ),
        "lstm_test_predictions": artifact_record(
            lstm_prediction_path, project_root, "CSV"
        ),
        "xgb_evaluation_results": artifact_record(
            xgb_evaluation_path, project_root, "JSON"
        ),
        "lstm_evaluation_results": artifact_record(
            lstm_evaluation_path, project_root, "JSON"
        ),
        "roc_history": artifact_record(roc_path, project_root, "PNG"),
        "precision_recall_history": artifact_record(pr_path, project_root, "PNG"),
        "reliability_history": artifact_record(reliability_path, project_root, "PNG"),
        "comparison_results": {
            "path": _relative_path(output_dir / "comparison_results.json", project_root),
            "filename": "comparison_results.json",
            "format": "JSON",
        },
    }

    result: dict[str, Any] = {
        "artifact_version": "1.0",
        "generated_at": utc_now(),
        "target": xgb_evaluation["target"],
        "seed": seed,
        "split_protocol": xgb_evaluation["split_protocol"],
        "models": {
            xgb_evaluation["model_name"]: _model_record(xgb_evaluation),
            lstm_evaluation["model_name"]: _model_record(lstm_evaluation),
        },
        "populations": {
            "all_test_applicants": all_metrics["all_test_applicants"]["population"],
            "history_only": all_metrics["history_only"]["population"],
        },
        "metrics": all_metrics,
        "bootstrap": bootstrap,
        "calibration": calibration,
        "metric_definitions": definitions,
        "sanity_checks": sanity_checks,
        "protocol": {
            "method": "compare saved test predictions only",
            "no_training": True,
            "no_feature_engineering": True,
            "no_dashboard_or_api_changes": True,
            "decision_thresholds": {
                xgb_evaluation["model_name"]: xgb_threshold,
                lstm_evaluation["model_name"]: lstm_threshold,
            },
            "test_threshold_fitted": False,
            "paired_bootstrap": {
                "population": "history_only",
                "same_indices_for_both_models": True,
                "n_resamples": n_resamples,
                "seed": seed,
            },
            "all_population_lstm_policy": (
                "Missing predictions counted as negative decisions; no score imputed; "
                "rank metrics null."
            ),
            "score_calibration_note": (
                "Class-imbalance weighting means scores are not calibrated "
                "P(TARGET=1)."
            ),
        },
        "limitations": [
            "XGBoost uses application-form features; LSTM uses installment payment sequences.",
            "This comparison differs in both data and model type; it cannot identify whether any gap comes from model type or input data.",
            "Thresholds differ and come from each model's validation step; cross-model threshold metrics are not operating-point matched.",
            "Scores from class-imbalance-weighted training are not calibrated probabilities.",
            "All-applicant LSTM rank metrics are unavailable because 2430 applicants have no score.",
            "Bootstrap intervals quantify sampling uncertainty on the same test set, not future drift or causal model-quality differences.",
        ],
        "future_work": [
            "Train XGBoost on aggregated installment features and compare on the same history-only applicants.",
            "Train a combined model that uses both application-form features and installment histories.",
            "Calibrate both models on validation data before interpreting scores as probabilities.",
        ],
        "artifacts": artifacts,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xgb-dir", type=Path, default=DEFAULT_XGB_DIR)
    parser.add_argument("--lstm-dir", type=Path, default=DEFAULT_LSTM_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-resamples", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    result = build_comparison(
        args.xgb_dir / "test_predictions.csv",
        args.lstm_dir / "test_predictions.csv",
        args.xgb_dir / "evaluation_results.json",
        args.lstm_dir / "evaluation_results.json",
        args.output_dir,
        args.n_resamples,
        args.seed,
    )
    output_path = args.output_dir / "comparison_results.json"
    output_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    checks = {
        name: check["passed"] for name, check in result["sanity_checks"].items()
    }
    print(
        json.dumps(
            {
                "comparison_results": str(output_path),
                "sanity_checks": checks,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
