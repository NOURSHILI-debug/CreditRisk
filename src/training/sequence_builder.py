from __future__ import annotations

import heapq
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTALLMENTS_PATH = (
    PROJECT_ROOT / "data" / "raw" / "installments_payments.csv"
)
SEQUENCE_LENGTH = 64
FEATURE_NAMES = (
    "scheduled_day_days",
    "installment_number",
    "installment_version",
    "payment_delay_days",
    "payment_ratio",
    "nonpositive_scheduled_amount_flag",
)
REQUIRED_COLUMNS = (
    "SK_ID_PREV",
    "SK_ID_CURR",
    "NUM_INSTALMENT_VERSION",
    "NUM_INSTALMENT_NUMBER",
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
)
INSTALLMENT_DTYPES = {
    "SK_ID_PREV": "int32",
    "SK_ID_CURR": "int32",
    "NUM_INSTALMENT_VERSION": "float32",
    "NUM_INSTALMENT_NUMBER": "int32",
    "DAYS_INSTALMENT": "float32",
    "DAYS_ENTRY_PAYMENT": "float32",
    "AMT_INSTALMENT": "float32",
    "AMT_PAYMENT": "float32",
}
CLIP_QUANTILES = (0.01, 0.99)
SCALED_CLIP_LIMIT = 5.0
DEFAULT_CHUNKSIZE = 500_000
DEFAULT_MAX_SCALER_ROWS = 500_000
SEED = 42

_HeapEntry = tuple[tuple[float, int, float, int], int, np.ndarray]


@dataclass(frozen=True)
class SequenceBatch:
    sequences: np.ndarray
    mask: np.ndarray
    applicant_ids: np.ndarray
    no_history_ids: list[int]


@dataclass(frozen=True)
class BuildStats:
    rows_scanned: int
    safe_rows: int
    future_rows_excluded: int
    missing_entry_rows_excluded: int
    requested_applicants: int
    applicants_with_history: int
    applicants_without_history: int


def _safe_mask(chunk: pd.DataFrame) -> pd.Series:
    return (
        chunk["DAYS_INSTALMENT"].notna()
        & chunk["DAYS_ENTRY_PAYMENT"].notna()
        & chunk["DAYS_INSTALMENT"].le(0)
        & chunk["DAYS_ENTRY_PAYMENT"].le(0)
    )


def _feature_row(row: Any) -> tuple[tuple[float, int, float, int], np.ndarray]:
    scheduled = float(row.DAYS_INSTALMENT)
    entry = float(row.DAYS_ENTRY_PAYMENT)
    number = (
        int(row.NUM_INSTALMENT_NUMBER)
        if np.isfinite(row.NUM_INSTALMENT_NUMBER)
        else 0
    )
    version = (
        float(row.NUM_INSTALMENT_VERSION)
        if np.isfinite(row.NUM_INSTALMENT_VERSION)
        else 0.0
    )
    previous = int(row.SK_ID_PREV) if np.isfinite(row.SK_ID_PREV) else 0
    instalment = (
        float(row.AMT_INSTALMENT) if np.isfinite(row.AMT_INSTALMENT) else 0.0
    )
    payment = float(row.AMT_PAYMENT) if np.isfinite(row.AMT_PAYMENT) else 0.0
    nonpositive = not np.isfinite(row.AMT_INSTALMENT) or instalment <= 0
    ratio = 0.0 if nonpositive or not np.isfinite(row.AMT_PAYMENT) else payment / instalment
    key = (scheduled, number, version, previous)
    values = np.array(
        [
            scheduled,
            float(number),
            version,
            entry - scheduled,
            ratio,
            float(nonpositive),
        ],
        dtype=np.float32,
    )
    return key, values


def _collect_buffers(
    installments_path: Path,
    applicant_ids: set[int],
    sequence_length: int,
    chunksize: int,
) -> tuple[dict[int, list[_HeapEntry]], BuildStats]:
    buffers: dict[int, list[_HeapEntry]] = {}
    counter = itertools.count()
    rows_scanned = 0
    safe_rows = 0
    future_rows = 0
    missing_entry_rows = 0
    reader = pd.read_csv(
        installments_path,
        usecols=list(REQUIRED_COLUMNS),
        dtype=INSTALLMENT_DTYPES,
        chunksize=chunksize,
    )
    for chunk in reader:
        rows_scanned += int(len(chunk))
        future = chunk["DAYS_INSTALMENT"].gt(0) | chunk["DAYS_ENTRY_PAYMENT"].gt(0)
        missing_entry = chunk["DAYS_ENTRY_PAYMENT"].isna()
        future_rows += int(future.sum())
        missing_entry_rows += int(missing_entry.sum())
        safe = _safe_mask(chunk) & chunk["SK_ID_CURR"].isin(applicant_ids)
        safe_rows += int(safe.sum())
        if not safe.any():
            continue
        for row in chunk.loc[safe].itertuples(index=False):
            applicant = int(row.SK_ID_CURR)
            key, values = _feature_row(row)
            buffer = buffers.setdefault(applicant, [])
            entry = (key, next(counter), values)
            if len(buffer) < sequence_length:
                heapq.heappush(buffer, entry)
            elif key > buffer[0][0]:
                heapq.heapreplace(buffer, entry)
    stats = BuildStats(
        rows_scanned=rows_scanned,
        safe_rows=safe_rows,
        future_rows_excluded=future_rows,
        missing_entry_rows_excluded=missing_entry_rows,
        requested_applicants=len(applicant_ids),
        applicants_with_history=len(buffers),
        applicants_without_history=len(applicant_ids) - len(buffers),
    )
    return buffers, stats


def _sample_rows(
    buffers: dict[int, list[_HeapEntry]],
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    sample: list[np.ndarray] = []
    seen = 0
    for applicant in sorted(buffers):
        for entry in buffers[applicant]:
            seen += 1
            if len(sample) < max_rows:
                sample.append(entry[2])
            else:
                position = int(rng.integers(0, seen))
                if position < max_rows:
                    sample[position] = entry[2]
    if not sample:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), seen
    return np.vstack(sample).astype(np.float32, copy=False), seen


def fit_scaler_params(
    buffers: dict[int, list[_HeapEntry]],
    *,
    source_split: str,
    max_rows: int = DEFAULT_MAX_SCALER_ROWS,
    seed: int = SEED,
) -> dict[str, Any]:
    matrix, population_rows = _sample_rows(buffers, max_rows, seed)
    features: dict[str, Any] = {}
    lower: np.ndarray
    upper: np.ndarray
    if matrix.shape[0] == 0:
        lower = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        upper = np.ones(len(FEATURE_NAMES), dtype=np.float32)
    else:
        lower = np.percentile(matrix, 1, axis=0).astype(np.float32)
        upper = np.percentile(matrix, 99, axis=0).astype(np.float32)
    clipped = np.clip(matrix, lower, upper) if matrix.shape[0] else matrix
    mean = clipped.mean(axis=0).astype(np.float32) if clipped.shape[0] else lower
    std = clipped.std(axis=0).astype(np.float32) if clipped.shape[0] else upper
    std = np.where(std <= 0, np.float32(1.0), std).astype(np.float32)
    for index, name in enumerate(FEATURE_NAMES):
        features[name] = {
            "clip_min": float(lower[index]),
            "clip_max": float(upper[index]),
            "mean": float(mean[index]),
            "std": float(std[index]),
        }
    return {
        "feature_names": list(FEATURE_NAMES),
        "source_split": source_split,
        "clip_quantiles": list(CLIP_QUANTILES),
        "scaled_clip_limit": SCALED_CLIP_LIMIT,
        "fitted_applicant_count": len(buffers),
        "population_row_count": population_rows,
        "sample_row_count": int(matrix.shape[0]),
        "features": features,
    }


def transform_features(
    values: np.ndarray,
    scaler_params: dict[str, Any],
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    output = np.empty_like(matrix)
    for index, name in enumerate(FEATURE_NAMES):
        params = scaler_params["features"][name]
        clipped = np.clip(matrix[:, index], params["clip_min"], params["clip_max"])
        output[:, index] = (clipped - params["mean"]) / params["std"]
    return np.clip(output, -SCALED_CLIP_LIMIT, SCALED_CLIP_LIMIT).astype(
        np.float32, copy=False
    )


def build_sequences(
    installments_path: Path,
    applicant_ids: list[int] | np.ndarray,
    *,
    sequence_length: int = SEQUENCE_LENGTH,
    chunksize: int = DEFAULT_CHUNKSIZE,
    scaler_params: dict[str, Any] | None = None,
    fit_scaler: bool = False,
    scaler_path: Path | None = None,
    source_split: str = "train",
    max_scaler_rows: int = DEFAULT_MAX_SCALER_ROWS,
    seed: int = SEED,
) -> tuple[SequenceBatch, BuildStats, dict[str, Any] | None]:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    if fit_scaler and scaler_params is not None:
        raise ValueError("fit_scaler and scaler_params are mutually exclusive")
    if not fit_scaler and scaler_params is None:
        raise ValueError("scaler_params is required when fit_scaler is False")

    installments_path = Path(installments_path)
    if not installments_path.is_file():
        raise FileNotFoundError(f"installments CSV not found: {installments_path}")

    ordered_ids = [int(value) for value in applicant_ids]
    id_set = set(ordered_ids)
    buffers, stats = _collect_buffers(
        installments_path, id_set, sequence_length, chunksize
    )
    fitted: dict[str, Any] | None = None
    if fit_scaler:
        fitted = fit_scaler_params(
            buffers, source_split=source_split, max_rows=max_scaler_rows, seed=seed
        )
        if scaler_path is not None:
            scaler_path = Path(scaler_path)
            scaler_path.parent.mkdir(parents=True, exist_ok=True)
            scaler_path.write_text(
                json.dumps(fitted, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        scaler_params = fitted
    assert scaler_params is not None

    history_ids = [applicant for applicant in ordered_ids if applicant in buffers]
    no_history_ids = [applicant for applicant in ordered_ids if applicant not in buffers]
    sequences = np.zeros(
        (len(history_ids), sequence_length, len(FEATURE_NAMES)), dtype=np.float32
    )
    mask = np.zeros((len(history_ids), sequence_length), dtype=np.float32)
    for row_index, applicant in enumerate(history_ids):
        rows = sorted(buffers[applicant], key=lambda entry: entry[0])
        raw = np.stack([entry[2] for entry in rows])
        transformed = transform_features(raw, scaler_params)
        length = len(rows)
        start = sequence_length - length
        sequences[row_index, start:] = transformed
        mask[row_index, start:] = 1.0
    batch = SequenceBatch(
        sequences=sequences,
        mask=mask,
        applicant_ids=np.asarray(history_ids, dtype=np.int32),
        no_history_ids=no_history_ids,
    )
    return batch, stats, fitted


def load_scaler(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
