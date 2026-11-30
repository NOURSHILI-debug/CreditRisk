from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import (
    BOOTSTRAP_METRIC_NAMES,
    _safe_float,
    compute_metrics,
)

REQUIRED_COLUMNS = ("SK_ID_CURR", "y_true", "probability", "prediction")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_record(path: Path, project_root: Path, file_format: str) -> dict[str, object]:
    try:
        relative_path = path.relative_to(project_root).as_posix()
    except ValueError:
        relative_path = str(path)
    return {
        "path": relative_path,
        "filename": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "format": file_format,
    }


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_predictions(path: Path, threshold: float) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")
    frame = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    if frame["SK_ID_CURR"].duplicated().any():
        raise ValueError(f"Duplicate SK_ID_CURR values in {path}")
    if not frame["y_true"].isin([0, 1]).all():
        raise ValueError(f"y_true must be 0 or 1 in {path}")
    if not frame["prediction"].isin([0, 1]).all():
        raise ValueError(f"prediction must be 0 or 1 in {path}")
    probabilities = frame["probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"probability must be finite and in [0, 1] in {path}")
    expected = (probabilities >= threshold).astype(int)
    mismatches = int((frame["prediction"].to_numpy(dtype=int) != expected).sum())
    if mismatches:
        raise ValueError(
            f"{mismatches} predictions do not match threshold {threshold} in {path}"
        )
    frame["SK_ID_CURR"] = frame["SK_ID_CURR"].astype(np.int64)
    frame["y_true"] = frame["y_true"].astype(np.int8)
    frame["prediction"] = frame["prediction"].astype(np.int8)
    return frame.sort_values("SK_ID_CURR").reset_index(drop=True)


def id_check(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, object]:
    reference_ids = set(reference["SK_ID_CURR"].tolist())
    candidate_ids = set(candidate["SK_ID_CURR"].tolist())
    common = reference_ids & candidate_ids
    return {
        "reference_n": len(reference_ids),
        "candidate_n": len(candidate_ids),
        "common_n": len(common),
        "candidate_not_in_reference_n": len(candidate_ids - reference_ids),
        "reference_not_in_candidate_n": len(reference_ids - candidate_ids),
        "candidate_is_subset_of_reference": candidate_ids.issubset(reference_ids),
    }


def label_agreement(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, object]:
    merged = reference[["SK_ID_CURR", "y_true"]].merge(
        candidate[["SK_ID_CURR", "y_true"]],
        on="SK_ID_CURR",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError("No common SK_ID_CURR values to compare")
    mismatches = int((merged["y_true_reference"] != merged["y_true_candidate"]).sum())
    return {
        "common_n": int(len(merged)),
        "mismatch_n": mismatches,
        "agree": mismatches == 0,
    }


def history_frames(
    reference: pd.DataFrame, candidate: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = sorted(
        set(reference["SK_ID_CURR"].tolist()) & set(candidate["SK_ID_CURR"].tolist())
    )
    reference_history = (
        reference.set_index("SK_ID_CURR").loc[common].reset_index().copy()
    )
    candidate_history = (
        candidate.set_index("SK_ID_CURR").loc[common].reset_index().copy()
    )
    return reference_history, candidate_history


def bootstrap_indices(
    n_samples: int, n_resamples: int, seed: int
) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        yield rng.integers(0, n_samples, size=n_samples)


def _ci(values: list[float]) -> tuple[float | None, float | None, int]:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    if not finite:
        return None, None, 0
    low, high = np.quantile(np.asarray(finite, dtype=float), [0.025, 0.975])
    return float(low), float(high), len(finite)


def paired_bootstrap(
    left: dict[str, Any],
    right: dict[str, Any],
    n_resamples: int,
    seed: int,
    metric_names: tuple[str, ...] = BOOTSTRAP_METRIC_NAMES,
    metric_fn=compute_metrics,
) -> dict[str, object]:
    left_name = str(left["model_name"])
    right_name = str(right["model_name"])
    left_y = np.asarray(left["y_true"], dtype=np.int8)
    right_y = np.asarray(right["y_true"], dtype=np.int8)
    if len(left_y) != len(right_y):
        raise ValueError("Paired bootstrap requires equal sample counts")
    n_samples = len(left_y)

    samples: dict[str, list[tuple[float | None, float | None]]] = {
        name: [] for name in metric_names
    }
    for indices in bootstrap_indices(n_samples, n_resamples, seed):
        left_metrics = metric_fn(
            left_y[indices],
            np.asarray(left["probability"], dtype=float)[indices],
            np.asarray(left["prediction"], dtype=np.int8)[indices],
            left["threshold"],
        )
        right_metrics = metric_fn(
            right_y[indices],
            np.asarray(right["probability"], dtype=float)[indices],
            np.asarray(right["prediction"], dtype=np.int8)[indices],
            right["threshold"],
        )
        for name in metric_names:
            left_value = _safe_float(left_metrics.get(name))
            right_value = _safe_float(right_metrics.get(name))
            samples[name].append((left_value, right_value))

    point_left = metric_fn(
        left_y,
        np.asarray(left["probability"], dtype=float),
        np.asarray(left["prediction"], dtype=np.int8),
        left["threshold"],
    )
    point_right = metric_fn(
        right_y,
        np.asarray(right["probability"], dtype=float),
        np.asarray(right["prediction"], dtype=np.int8),
        right["threshold"],
    )

    metrics: dict[str, dict[str, object]] = {}
    for name in metric_names:
        pairs = samples[name]
        left_values = [pair[0] for pair in pairs]
        right_values = [pair[1] for pair in pairs]
        difference_values: list[float] = []
        for left_value, right_value in pairs:
            if left_value is None or right_value is None:
                continue
            difference_values.append(left_value - right_value)
        left_low, left_high, left_n = _ci(left_values)
        right_low, right_high, right_n = _ci(right_values)
        diff_low, diff_high, diff_n = _ci(difference_values)
        difference_point = _safe_float(
            (point_left.get(name) or 0.0) - (point_right.get(name) or 0.0)
        )
        if point_left.get(name) is None or point_right.get(name) is None:
            difference_point = None
        significant = None
        if diff_low is not None and diff_high is not None:
            significant = (diff_low > 0.0) or (diff_high < 0.0)
        metrics[name] = {
            left_name: {
                "point": _safe_float(point_left.get(name)),
                "ci_low": left_low,
                "ci_high": left_high,
                "n_valid": left_n,
            },
            right_name: {
                "point": _safe_float(point_right.get(name)),
                "ci_low": right_low,
                "ci_high": right_high,
                "n_valid": right_n,
            },
            f"{left_name}_minus_{right_name}": {
                "point": difference_point,
                "ci_low": diff_low,
                "ci_high": diff_high,
                "n_valid": diff_n,
                "significant": significant,
            },
        }

    return {
        "population": "history_only",
        "n_samples": n_samples,
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "paired percentile bootstrap; identical resampled indices for both models",
        "metrics": metrics,
    }


def bootstrap_intervals_valid(bootstrap: dict[str, object]) -> bool:
    metrics = bootstrap.get("metrics")
    if not isinstance(metrics, dict):
        return False
    for record in metrics.values():
        if not isinstance(record, dict):
            return False
        for model_record in record.values():
            if not isinstance(model_record, dict):
                return False
            point = model_record.get("point")
            low = model_record.get("ci_low")
            high = model_record.get("ci_high")
            n_valid = model_record.get("n_valid")
            if low is None or high is None or n_valid == 0:
                if point is not None:
                    return False
                continue
            if low > high:
                return False
            if "significant" in model_record and not isinstance(
                model_record["significant"], bool
            ):
                return False
    return True
