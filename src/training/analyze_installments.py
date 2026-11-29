from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import sys
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTALLMENTS_PATH = (
    PROJECT_ROOT / "data" / "raw" / "installments_payments.csv"
)
DEFAULT_APPLICATIONS_PATH = PROJECT_ROOT / "data" / "raw" / "application_train.csv"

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
APPLICATION_DTYPES = {"SK_ID_CURR": "int32"}


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_working_set_bytes() -> int | None:
    if sys.platform != "win32":
        return None
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_MemoryCounters),
        wintypes.DWORD,
    ]
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    handle = kernel32.GetCurrentProcess()
    ok = kernel32.K32GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb
    )
    if not ok:
        return None
    return int(counters.PeakWorkingSetSize)


def _distribution(values: list[int]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.int64)
    if array.size == 0:
        return {
            "n": 0,
            "min": None,
            "median": None,
            "p90": None,
            "p99": None,
            "max": None,
        }
    percentiles = np.percentile(array, [50, 90, 99])
    return {
        "n": int(array.size),
        "min": int(array.min()),
        "median": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p99": float(percentiles[2]),
        "max": int(array.max()),
    }


def analyze_installments(
    installments_path: Path = DEFAULT_INSTALLMENTS_PATH,
    applications_path: Path = DEFAULT_APPLICATIONS_PATH,
    chunksize: int = 500_000,
) -> dict[str, Any]:
    installments_path = Path(installments_path)
    applications_path = Path(applications_path)
    if not installments_path.is_file():
        raise FileNotFoundError(f"installments CSV not found: {installments_path}")
    if not applications_path.is_file():
        raise FileNotFoundError(f"applications CSV not found: {applications_path}")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")

    columns_present = pd.read_csv(installments_path, nrows=0).columns.tolist()
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns_present]
    if missing_columns:
        raise ValueError(f"missing required columns: {missing_columns}")

    tracemalloc.start()
    try:
        applications = pd.read_csv(
            applications_path,
            usecols=["SK_ID_CURR"],
            dtype=APPLICATION_DTYPES,
        )
        application_ids = {
            int(value) for value in applications["SK_ID_CURR"].dropna().unique()
        }
        del applications

        total_rows = 0
        missing_values = {column: 0 for column in REQUIRED_COLUMNS}
        history_lengths: Counter[int] = Counter()
        safe_history_lengths: Counter[int] = Counter()
        installment_ids: set[int] = set()
        safe_installment_ids: set[int] = set()
        previous_credit_ids: set[int] = set()
        days_instalment_after = 0
        days_entry_after = 0
        either_after = 0
        entry_missing = 0
        safe_rows = 0
        amt_instalment_zero = 0
        amt_instalment_nonpositive = 0
        safe_amt_instalment_nonpositive = 0

        reader = pd.read_csv(
            installments_path,
            usecols=list(REQUIRED_COLUMNS),
            dtype=INSTALLMENT_DTYPES,
            chunksize=chunksize,
        )
        for chunk in reader:
            total_rows += int(len(chunk))
            for column in REQUIRED_COLUMNS:
                missing_values[column] += int(chunk[column].isna().sum())

            customer_ids = chunk["SK_ID_CURR"].dropna().astype(int)
            history_lengths.update(customer_ids.value_counts().to_dict())
            installment_ids.update(int(value) for value in customer_ids.unique())
            previous_credit_ids.update(
                int(value)
                for value in chunk["SK_ID_PREV"].dropna().astype(int).unique()
            )

            scheduled_future = chunk["DAYS_INSTALMENT"] > 0
            entry_future = chunk["DAYS_ENTRY_PAYMENT"] > 0
            future = scheduled_future | entry_future
            entry_missing_chunk = chunk["DAYS_ENTRY_PAYMENT"].isna()
            safe = chunk["DAYS_INSTALMENT"].le(0) & chunk["DAYS_ENTRY_PAYMENT"].le(0)
            safe_customers = customer_ids[safe]
            safe_history_lengths.update(safe_customers.value_counts().to_dict())
            safe_installment_ids.update(int(value) for value in safe_customers.unique())

            days_instalment_after += int(scheduled_future.sum())
            days_entry_after += int(entry_future.sum())
            either_after += int(future.sum())
            entry_missing += int(entry_missing_chunk.sum())
            safe_rows += int(safe.sum())
            amt_instalment_zero += int(chunk["AMT_INSTALMENT"].eq(0).sum())
            amt_instalment_nonpositive += int(chunk["AMT_INSTALMENT"].le(0).sum())
            safe_amt_instalment_nonpositive += int(
                (safe & chunk["AMT_INSTALMENT"].le(0)).sum()
            )

        linked_ids = installment_ids & application_ids
        safe_linked_ids = safe_installment_ids & application_ids
        without_history = len(application_ids) - len(linked_ids)
        safe_without_history = len(application_ids) - len(safe_linked_ids)
        all_lengths = list(history_lengths.values())
        safe_linked_lengths = [
            count
            for customer, count in safe_history_lengths.items()
            if customer in application_ids
        ]
        length_thresholds = (24, 48, 64, 100, 188)
        threshold_counts = {
            str(threshold): sum(1 for value in safe_linked_lengths if value <= threshold)
            for threshold in length_thresholds
        }
        linked_lengths = [
            count
            for customer, count in history_lengths.items()
            if customer in application_ids
        ]
        current_heap, peak_heap = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    windows_peak = peak_working_set_bytes()
    result: dict[str, Any] = {
        "installments_path": str(installments_path),
        "applications_path": str(applications_path),
        "chunksize": chunksize,
        "columns_present": columns_present,
        "missing_required_columns": missing_columns,
        "rows": total_rows,
        "application_applicants": len(application_ids),
        "installment_applicants": len(installment_ids),
        "distinct_previous_credit_ids": len(previous_credit_ids),
        "installment_applicants_in_application_train": len(linked_ids),
        "installment_applicants_not_in_application_train": len(installment_ids - application_ids),
        "application_applicants_with_history": len(linked_ids),
        "application_applicants_without_history": without_history,
        "share_application_applicants_with_history": (
            len(linked_ids) / len(application_ids) if application_ids else None
        ),
        "share_application_applicants_without_history": (
            without_history / len(application_ids) if application_ids else None
        ),
        "application_applicants_with_safe_history": len(safe_linked_ids),
        "application_applicants_without_safe_history": safe_without_history,
        "share_application_applicants_with_safe_history": (
            len(safe_linked_ids) / len(application_ids) if application_ids else None
        ),
        "share_application_applicants_without_safe_history": (
            safe_without_history / len(application_ids) if application_ids else None
        ),
        "history_length_all_installment_applicants": _distribution(all_lengths),
        "history_length_application_train_applicants": _distribution(linked_lengths),
        "history_length_safe_application_train_applicants": _distribution(
            safe_linked_lengths
        ),
        "safe_history_length_threshold_coverage": {
            threshold: {
                "applicants": count,
                "share_of_applicants_with_safe_history": (
                    count / len(safe_linked_lengths) if safe_linked_lengths else None
                ),
            }
            for threshold, count in threshold_counts.items()
        },
        "missing_values": missing_values,
        "leakage": {
            "DAYS_INSTALMENT > 0": days_instalment_after,
            "DAYS_ENTRY_PAYMENT > 0": days_entry_after,
            "DAYS_INSTALMENT > 0 OR DAYS_ENTRY_PAYMENT > 0": either_after,
            "DAYS_ENTRY_PAYMENT missing": entry_missing,
            "safe_rows": safe_rows,
            "excluded_rows": total_rows - safe_rows,
            "safe_rows_with_AMT_INSTALMENT <= 0": safe_amt_instalment_nonpositive,
        },
        "amount_checks": {
            "AMT_INSTALMENT == 0": amt_instalment_zero,
            "AMT_INSTALMENT <= 0": amt_instalment_nonpositive,
            "AMT_PAYMENT missing": missing_values["AMT_PAYMENT"],
        },
        "memory": {
            "python_tracemalloc_current_mb": round(current_heap / 1024**2, 2),
            "python_tracemalloc_peak_mb": round(peak_heap / 1024**2, 2),
            "windows_peak_working_set_mb": (
                round(windows_peak / 1024**2, 2) if windows_peak is not None else None
            ),
        },
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installments", type=Path, default=DEFAULT_INSTALLMENTS_PATH)
    parser.add_argument("--applications", type=Path, default=DEFAULT_APPLICATIONS_PATH)
    parser.add_argument("--chunksize", type=int, default=500_000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = analyze_installments(
        installments_path=args.installments,
        applications_path=args.applications,
        chunksize=args.chunksize,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
