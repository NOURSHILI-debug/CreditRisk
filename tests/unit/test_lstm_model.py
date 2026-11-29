from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from processing.preprocessing import ID_COLUMN, TARGET_COLUMN
from training import train_xgboost as xgb_train
from training.sequence_builder import FEATURE_NAMES, SEQUENCE_LENGTH
from training.train_lstm import (
    MaskedLSTM,
    SPLIT_RATIOS,
    choose_threshold,
    compute_metrics,
    set_seeds,
    split_application_data,
)


def _application_data(n_rows: int = 200) -> pd.DataFrame:
    targets = np.tile(np.asarray([0, 0, 0, 1]), n_rows // 4)
    return pd.DataFrame(
        {
            ID_COLUMN: np.arange(1000, 1000 + len(targets), dtype=np.int32),
            TARGET_COLUMN: targets.astype(np.int8),
        }
    )


def test_split_uses_exact_xgboost_logic() -> None:
    data = _application_data()
    actual = split_application_data(data)
    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN].astype(int)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=SPLIT_RATIOS["validation"] + SPLIT_RATIOS["test"],
        stratify=y,
        random_state=xgb_train.SEED,
    )
    X_val, X_test, _, _ = train_test_split(
        X_holdout,
        y_holdout,
        test_size=0.5,
        stratify=y_holdout,
        random_state=xgb_train.SEED,
    )
    assert set(actual[0][ID_COLUMN]) == set(X_train[ID_COLUMN])
    assert set(actual[1][ID_COLUMN]) == set(X_val[ID_COLUMN])
    assert set(actual[2][ID_COLUMN]) == set(X_test[ID_COLUMN])
    assert len(actual[0]) == 140
    assert len(actual[1]) == 30
    assert len(actual[2]) == 30


def test_split_ids_match_saved_xgboost_artifacts(project_root: Path) -> None:
    data_path = project_root / "data" / "raw" / "application_train.csv"
    val_path = project_root / "models" / "local_v2" / "validation_predictions.csv"
    test_path = project_root / "models" / "local_v2" / "test_predictions.csv"
    if not all(path.is_file() for path in (data_path, val_path, test_path)):
        pytest.skip("real split artifacts are not present locally")

    data = pd.read_csv(
        data_path,
        usecols=[ID_COLUMN, TARGET_COLUMN],
        dtype={ID_COLUMN: "int32", TARGET_COLUMN: "int8"},
    )
    _, X_val, X_test, _, _, _ = split_application_data(data)
    saved_val = set(pd.read_csv(val_path, usecols=[ID_COLUMN])[ID_COLUMN].astype(int))
    saved_test = set(pd.read_csv(test_path, usecols=[ID_COLUMN])[ID_COLUMN].astype(int))
    assert saved_val == set(X_val[ID_COLUMN].astype(int))
    assert saved_test == set(X_test[ID_COLUMN].astype(int))
    assert saved_val.isdisjoint(saved_test)


def test_metrics_layout_matches_xgboost() -> None:
    truth = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.1, 0.4, 0.6, 0.9])
    actual = compute_metrics(truth, probabilities, threshold=0.5)
    expected = xgb_train.compute_metrics(truth, probabilities, threshold=0.5)
    assert set(actual) == set(expected)
    for key in (
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "predicted_positive_rate",
        "observed_positive_rate",
    ):
        assert float(actual[key]) == pytest.approx(float(expected[key]))


def test_threshold_is_selected_from_supplied_validation_labels_only() -> None:
    truth = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.2, 0.4, 0.6, 0.8])
    threshold = choose_threshold(truth, probabilities)
    assert 0.01 <= threshold <= 0.99
    assert threshold in np.linspace(0.01, 0.99, 99)


def test_model_forward_backward_and_determinism() -> None:
    input_size = len(FEATURE_NAMES)
    sequences = torch.randn(4, SEQUENCE_LENGTH, input_size)
    mask = torch.zeros(4, SEQUENCE_LENGTH)
    for row, length in enumerate((1, 3, 5, SEQUENCE_LENGTH)):
        mask[row, SEQUENCE_LENGTH - length :] = 1

    set_seeds(42)
    model = MaskedLSTM(input_size=input_size)
    logits = model(sequences, mask)
    assert logits.shape == (4,)
    loss = nn.BCEWithLogitsLoss()(logits, torch.as_tensor([0.0, 1.0, 0.0, 1.0]))
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

    set_seeds(42)
    first = MaskedLSTM(input_size=input_size)
    set_seeds(42)
    second = MaskedLSTM(input_size=input_size)
    assert all(
        torch.equal(first_parameter, second_parameter)
        for first_parameter, second_parameter in zip(
            first.parameters(), second.parameters()
        )
    )
