from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.sequence_builder import (
    FEATURE_NAMES,
    REQUIRED_COLUMNS,
    SEQUENCE_LENGTH,
    build_sequences,
    transform_features,
)


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    rows: list[tuple[int, int, float, int, float, float | None, float, float | None]] = []
    for number in range(1, 71):
        days = -76 + number
        delay = 0.0
        if number == 69:
            delay = 1.0
        if number == 70:
            delay = 2.0
        rows.append((10, 1, 0.0, number, days, days + delay, 100.0, 100.0))
    rows.reverse()
    rows.extend(
        [
            (20, 2, 0.0, 1, -10.0, -9.0, 100.0, 50.0),
            (20, 2, 0.0, 2, -5.0, None, 100.0, None),
            (30, 3, 0.0, 1, 1.0, 1.0, 100.0, 100.0),
            (40, 4, 0.0, 1, -2.0, -2.0, 0.0, 0.0),
            (50, 5, 0.0, 1, -100000.0, -100000.0, 100.0, 100.0),
        ]
    )
    installments_path = tmp_path / "installments.csv"
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(
        installments_path, index=False
    )
    applications_path = tmp_path / "applications.csv"
    pd.DataFrame(
        {"SK_ID_CURR": [1, 2, 3, 4, 5], "TARGET": [0, 1, 0, 1, 0]}
    ).to_csv(applications_path, index=False)
    return installments_path, applications_path


def test_sequence_shape_mask_padding_and_recent_truncation(tmp_path: Path) -> None:
    installments_path, _ = _write_fixture(tmp_path)
    batch, stats, scaler = build_sequences(
        installments_path,
        [1, 2, 3, 4],
        fit_scaler=True,
        scaler_path=tmp_path / "scaler.json",
    )
    assert scaler is not None
    assert batch.sequences.shape == (3, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    assert batch.mask.shape == (3, SEQUENCE_LENGTH)
    assert batch.applicant_ids.tolist() == [1, 2, 4]
    assert batch.no_history_ids == [3]
    assert np.all(batch.mask[0] == 1)
    assert np.all(batch.mask[1, :-1] == 0)
    assert batch.mask[1, -1] == 1
    assert np.isfinite(batch.sequences).all()

    delay_index = FEATURE_NAMES.index("payment_delay_days")
    expected_last = transform_features(
        np.asarray([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]], dtype=np.float32), scaler
    )[0, delay_index]
    expected_previous = transform_features(
        np.asarray([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32), scaler
    )[0, delay_index]
    assert batch.sequences[0, -1, delay_index] == pytest.approx(
        expected_last, abs=1e-6
    )
    assert batch.sequences[0, -2, delay_index] == pytest.approx(
        expected_previous, abs=1e-6
    )
    assert stats.future_rows_excluded == 1
    assert stats.missing_entry_rows_excluded == 1


def test_no_history_applicants_are_not_turned_into_sequences(tmp_path: Path) -> None:
    installments_path, _ = _write_fixture(tmp_path)
    batch, _, scaler = build_sequences(
        installments_path, [3], fit_scaler=True
    )
    assert batch.sequences.shape == (0, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    assert batch.mask.shape == (0, SEQUENCE_LENGTH)
    assert batch.applicant_ids.tolist() == []
    assert batch.no_history_ids == [3]
    assert scaler is not None


def test_scaler_uses_train_rows_only(tmp_path: Path) -> None:
    installments_path, _ = _write_fixture(tmp_path)
    _, _, scaler = build_sequences(installments_path, [1], fit_scaler=True)
    assert scaler is not None
    assert scaler["source_split"] == "train"
    assert scaler["fitted_applicant_count"] == 1
    assert scaler["features"]["scheduled_day_days"]["clip_min"] > -1000.0
    assert scaler["features"]["scheduled_day_days"]["clip_max"] <= -1.0

    value = np.asarray([[-100000.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    transformed = transform_features(value, scaler)[0, 0]
    params = scaler["features"]["scheduled_day_days"]
    clipped = np.clip(value[0, 0], params["clip_min"], params["clip_max"])
    expected = (clipped - params["mean"]) / params["std"]
    assert transformed == pytest.approx(expected, abs=1e-6)
    assert transformed > -5.0

    validation_batch, _, _ = build_sequences(
        installments_path, [5], scaler_params=scaler, source_split="validation"
    )
    assert validation_batch.no_history_ids == []
    assert validation_batch.sequences.shape == (1, SEQUENCE_LENGTH, len(FEATURE_NAMES))
