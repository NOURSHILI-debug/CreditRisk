from __future__ import annotations

from pathlib import Path

import pytest

from training.analyze_installments import (
    REQUIRED_COLUMNS,
    analyze_installments,
)


def _write_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    applications = tmp_path / "applications.csv"
    applications.write_text("SK_ID_CURR\n1\n2\n3\n4\n", encoding="utf-8")
    installments = tmp_path / "installments.csv"
    header = ",".join(REQUIRED_COLUMNS)
    rows = [
        "10,1,0,1,-10,-9,100,100",
        "10,1,0,2,-5,-5,200,180",
        "20,2,0,1,-7,,100,",
        "30,3,0,1,5,4,100,100",
        "40,9,0,1,-3,-2,100,100",
    ]
    installments.write_text(
        header + "\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    return installments, applications


def test_analyze_installments_profiles_small_fixture(tmp_path: Path) -> None:
    installments, applications = _write_fixtures(tmp_path)

    result = analyze_installments(installments, applications, chunksize=2)

    assert result["rows"] == 5
    assert result["columns_present"] == list(REQUIRED_COLUMNS)
    assert result["application_applicants"] == 4
    assert result["installment_applicants"] == 4
    assert result["distinct_previous_credit_ids"] == 4
    assert result["application_applicants_with_history"] == 3
    assert result["application_applicants_without_history"] == 1
    assert result["share_application_applicants_with_history"] == pytest.approx(0.75)
    assert result["share_application_applicants_without_history"] == pytest.approx(0.25)
    assert result["installment_applicants_not_in_application_train"] == 1
    assert result["application_applicants_with_safe_history"] == 1
    assert result["application_applicants_without_safe_history"] == 3
    assert result["share_application_applicants_with_safe_history"] == pytest.approx(0.25)
    assert result["history_length_all_installment_applicants"]["n"] == 4
    assert result["history_length_all_installment_applicants"]["min"] == 1
    assert result["history_length_all_installment_applicants"]["max"] == 2
    assert result["history_length_application_train_applicants"]["n"] == 3
    assert result["history_length_safe_application_train_applicants"]["n"] == 1
    assert result["safe_history_length_threshold_coverage"]["24"]["applicants"] == 1
    assert result["missing_values"]["DAYS_ENTRY_PAYMENT"] == 1
    assert result["missing_values"]["AMT_PAYMENT"] == 1
    assert result["leakage"]["DAYS_INSTALMENT > 0"] == 1
    assert result["leakage"]["DAYS_ENTRY_PAYMENT > 0"] == 1
    assert result["leakage"]["DAYS_INSTALMENT > 0 OR DAYS_ENTRY_PAYMENT > 0"] == 1
    assert result["leakage"]["DAYS_ENTRY_PAYMENT missing"] == 1
    assert result["leakage"]["safe_rows"] == 3
    assert result["leakage"]["excluded_rows"] == 2
    assert result["leakage"]["safe_rows_with_AMT_INSTALMENT <= 0"] == 0
    assert result["amount_checks"]["AMT_INSTALMENT == 0"] == 0
    assert result["memory"]["python_tracemalloc_peak_mb"] > 0


def test_analyze_installments_rejects_missing_file(tmp_path: Path) -> None:
    installments, applications = _write_fixtures(tmp_path)

    with pytest.raises(FileNotFoundError, match="installments CSV not found"):
        analyze_installments(tmp_path / "missing.csv", applications)


def test_analyze_installments_rejects_missing_columns(tmp_path: Path) -> None:
    installments, applications = _write_fixtures(tmp_path)
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("SK_ID_CURR,DAYS_INSTALMENT\n1,-1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        analyze_installments(invalid, applications)
