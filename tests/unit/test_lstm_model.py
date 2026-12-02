from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# torch is a training-only dependency (requirements-train.txt). CI installs the
# runtime + dev requirements only, so skip this module when torch is missing.
torch = pytest.importorskip("torch")

from sklearn.model_selection import train_test_split  # noqa: E402
from torch import nn  # noqa: E402

from processing.preprocessing import ID_COLUMN, TARGET_COLUMN  # noqa: E402
from training import train_xgboost as xgb_train  # noqa: E402
from training.sequence_builder import (  # noqa: E402
    FEATURE_NAMES,
    SEQUENCE_LENGTH,
    BuildStats,
    SequenceBatch,
)
from training.train_lstm import (  # noqa: E402
    MaskedLSTM,
    SPLIT_RATIOS,
    choose_threshold,
    compute_metrics,
    load_batch_cache,
    load_checkpoint,
    save_batch_cache,
    save_checkpoint,
    set_seeds,
    split_application_data,
    validate_model_metadata,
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


def test_batch_cache_round_trip(tmp_path: Path) -> None:
    sequences = np.arange(
        2 * SEQUENCE_LENGTH * len(FEATURE_NAMES), dtype=np.float32
    ).reshape(2, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    mask = np.ones((2, SEQUENCE_LENGTH), dtype=np.float32)
    batch = SequenceBatch(
        sequences=sequences,
        mask=mask,
        applicant_ids=np.asarray([1001, 1002], dtype=np.int64),
        no_history_ids=[2001],
    )
    stats = BuildStats(
        rows_scanned=10,
        safe_rows=8,
        future_rows_excluded=0,
        missing_entry_rows_excluded=1,
        requested_applicants=3,
        applicants_with_history=2,
        applicants_without_history=1,
    )

    save_batch_cache(tmp_path, "train", batch, stats)
    loaded_batch, loaded_stats = load_batch_cache(tmp_path, "train")

    assert np.array_equal(loaded_batch.sequences, sequences)
    assert np.array_equal(loaded_batch.mask, mask)
    assert np.array_equal(loaded_batch.applicant_ids, batch.applicant_ids)
    assert loaded_batch.no_history_ids == [2001]
    assert loaded_stats == stats


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = MaskedLSTM(input_size=len(FEATURE_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(42)
    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=4,
        best_score=0.25,
        best_epoch=3,
        best_state=best_state,
        epoch_history=[{"epoch": 4, "mean_loss": 0.5}],
        rng_state={
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "loader": generator.get_state(),
        },
    )
    loaded = load_checkpoint(path)

    assert loaded["epoch"] == 4
    assert loaded["best_score"] == pytest.approx(0.25)
    assert loaded["best_epoch"] == 3
    assert loaded["epoch_history"] == [{"epoch": 4, "mean_loss": 0.5}]
    restored = MaskedLSTM(input_size=len(FEATURE_NAMES))
    restored.load_state_dict(loaded["model_state_dict"])
    assert all(
        torch.equal(restored.state_dict()[key], value)
        for key, value in loaded["model_state_dict"].items()
    )


def test_validate_model_metadata_contract() -> None:
    metadata = {
        "model_name": "LSTM",
        "model_version": "local-v1",
        "model_hash": "abc123",
        "weights_sha256": "abc123",
        "torch_version": "2.15.0+cpu",
        "seed": 42,
        "sequence_length": 64,
        "feature_names": list(FEATURE_NAMES),
        "threshold": 0.5,
        "training_date": "2026-11-29T00:00:00+00:00",
        "split_description": "stratified 70/15/15",
        "target": {
            "name": TARGET_COLUMN,
            "positive_class": 1,
            "positive_label": "repayment difficulty",
            "probability_semantics": "P(TARGET=1)",
        },
    }

    assert validate_model_metadata(metadata) is True
    bad = dict(metadata)
    bad["target"] = dict(metadata["target"])
    bad["target"]["probability_semantics"] = "P(TARGET=0)"
    with pytest.raises(ValueError, match="probability_semantics"):
        validate_model_metadata(bad)
