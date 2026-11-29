from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from processing.preprocessing import ID_COLUMN, TARGET_COLUMN
from training.analyze_installments import peak_working_set_bytes
from training.sequence_builder import (
    DEFAULT_CHUNKSIZE,
    DEFAULT_INSTALLMENTS_PATH,
    FEATURE_NAMES,
    SEED,
    SEQUENCE_LENGTH,
    build_sequences,
    load_scaler,
)
from training.train_xgboost import (
    BASELINE_REFERENCE,
    SPLIT_RATIOS,
    artifact_record,
    compare_to_baseline,
    compute_metrics,
    sha256_file,
    split_application_data,
    split_summary,
)

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "application_train.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "local_lstm_v1"
MODEL_NAME = "LSTM"
MODEL_VERSION = "local-v1"
HIDDEN_SIZE = 64
NUM_LAYERS = 1
DROPOUT = 0.2
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001
PATIENCE = 2
EARLY_STOPPING_METRIC = "pr_auc"
THRESHOLD_GRID_STEPS = 99


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MaskedLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, sequences: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sequence_length = sequences.size(1)
        lengths = mask.sum(dim=1).long().clamp(min=1, max=sequence_length)
        positions = torch.arange(sequence_length, device=sequences.device).unsqueeze(0)
        gather_indices = (
            sequence_length - lengths.unsqueeze(1) + positions
        ).clamp(min=0, max=sequence_length - 1)
        valid = sequences.gather(
            1, gather_indices.unsqueeze(-1).expand(-1, -1, sequences.size(2))
        )
        packed = pack_padded_sequence(
            valid,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        padded_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sequence_length,
        )
        last_indices = (lengths - 1).view(-1, 1, 1).expand(
            -1, 1, self.hidden_size
        )
        last_output = padded_output.gather(1, last_indices).squeeze(1)
        return self.head(self.dropout(last_output)).squeeze(1)


def make_loader(
    sequences: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    dataset = TensorDataset(
        torch.from_numpy(sequences.astype(np.float32, copy=False)),
        torch.from_numpy(mask.astype(np.float32, copy=False)),
        torch.from_numpy(labels.astype(np.float32, copy=False)),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def predict_probabilities(model: MaskedLSTM, loader: DataLoader[Any]) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for sequences, mask, _ in loader:
            logits = model(sequences, mask)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    if not probabilities:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(probabilities).astype(np.float64, copy=False)


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.01, 0.99, THRESHOLD_GRID_STEPS)
    scores = [
        f1_score(y_true, probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def library_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    return versions


def train_lstm(
    data_path: Path = DATA_PATH,
    installments_path: Path = DEFAULT_INSTALLMENTS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
    max_applicants: int | None = None,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    patience: int = PATIENCE,
    seed: int = SEED,
) -> dict[str, Any]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_applicants is not None and max_applicants <= 0:
        raise ValueError("max_applicants must be positive")

    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(seed)
    tracemalloc.start()
    try:
        applications = pd.read_csv(
            data_path,
            usecols=[ID_COLUMN, TARGET_COLUMN],
            dtype={ID_COLUMN: "int32", TARGET_COLUMN: "int8"},
        )
        X_train_full, X_val_full, X_test_full, y_train, y_val, y_test = (
            split_application_data(applications)
        )
        split_ids = {
            "train": X_train_full[ID_COLUMN].to_numpy(dtype=np.int64),
            "validation": X_val_full[ID_COLUMN].to_numpy(dtype=np.int64),
            "test": X_test_full[ID_COLUMN].to_numpy(dtype=np.int64),
        }
        split_targets = {
            "train": y_train.to_numpy(dtype=np.int64),
            "validation": y_val.to_numpy(dtype=np.int64),
            "test": y_test.to_numpy(dtype=np.int64),
        }
        if max_applicants is not None:
            for name in split_ids:
                split_ids[name] = split_ids[name][:max_applicants]
                split_targets[name] = split_targets[name][:max_applicants]

        scaler_path = output_dir / "scaler.json"
        train_batch, train_stats, scaler = build_sequences(
            installments_path,
            split_ids["train"],
            sequence_length=SEQUENCE_LENGTH,
            chunksize=chunksize,
            fit_scaler=True,
            scaler_path=scaler_path,
            source_split="train",
            seed=seed,
        )
        assert scaler is not None
        val_batch, val_stats, _ = build_sequences(
            installments_path,
            split_ids["validation"],
            sequence_length=SEQUENCE_LENGTH,
            chunksize=chunksize,
            scaler_params=scaler,
            source_split="validation",
            seed=seed,
        )
        test_batch, test_stats, _ = build_sequences(
            installments_path,
            split_ids["test"],
            sequence_length=SEQUENCE_LENGTH,
            chunksize=chunksize,
            scaler_params=scaler,
            source_split="test",
            seed=seed,
        )

        batches = {
            "train": train_batch,
            "validation": val_batch,
            "test": test_batch,
        }
        labels: dict[str, np.ndarray] = {}
        label_maps = {
            name: dict(
                zip(
                    (int(value) for value in split_ids[name]),
                    (int(value) for value in split_targets[name]),
                )
            )
            for name in split_ids
        }
        for name, batch in batches.items():
            if len(batch.applicant_ids) == 0:
                raise ValueError(f"no applicants with safe history in {name} split")
            labels[name] = np.asarray(
                [label_maps[name][int(applicant)] for applicant in batch.applicant_ids],
                dtype=np.float32,
            )

        loaders = {
            name: make_loader(
                batch.sequences,
                batch.mask,
                labels[name],
                batch_size,
                name == "train",
                seed,
            )
            for name, batch in batches.items()
        }
        positive_count = int((labels["train"] == 1).sum())
        negative_count = int((labels["train"] == 0).sum())
        if positive_count == 0:
            raise ValueError("train split has no positive examples")
        pos_weight = negative_count / positive_count
        model = MaskedLSTM(input_size=len(FEATURE_NAMES))
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        best_state = copy.deepcopy(model.state_dict())
        best_score = -float("inf")
        best_epoch = 0
        epoch_history: list[dict[str, Any]] = []
        for epoch in range(epochs):
            epoch_started = time.perf_counter()
            model.train()
            batch_losses: list[float] = []
            for sequences, mask, targets in loaders["train"]:
                optimizer.zero_grad(set_to_none=True)
                logits = model(sequences, mask)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.detach()))
            validation_probabilities = predict_probabilities(
                model, loaders["validation"]
            )
            validation_probe = compute_metrics(
                labels["validation"], validation_probabilities, threshold=0.5
            )
            score = float(validation_probe[EARLY_STOPPING_METRIC])
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
            duration = time.perf_counter() - epoch_started
            epoch_history.append(
                {
                    "epoch": epoch + 1,
                    "mean_loss": float(np.mean(batch_losses)),
                    "first_batch_loss": batch_losses[0],
                    "last_batch_loss": batch_losses[-1],
                    "validation_pr_auc": validation_probe["pr_auc"],
                    "validation_roc_auc": validation_probe["roc_auc"],
                    "seconds": float(duration),
                    "improved": bool(improved),
                }
            )
            if epoch + 1 - best_epoch >= max(1, patience):
                break

        model.load_state_dict(best_state)
        validation_probabilities = predict_probabilities(model, loaders["validation"])
        threshold = choose_threshold(labels["validation"], validation_probabilities)
        validation_metrics = compute_metrics(
            labels["validation"], validation_probabilities, threshold=threshold
        )
        test_probabilities = predict_probabilities(model, loaders["test"])
        test_metrics = compute_metrics(
            labels["test"], test_probabilities, threshold=threshold
        )

        model_path = output_dir / "lstm_model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "input_size": len(FEATURE_NAMES),
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                },
            },
            model_path,
        )
        validation_predictions_path = output_dir / "validation_predictions.csv"
        test_predictions_path = output_dir / "test_predictions.csv"
        pd.DataFrame(
            {
                ID_COLUMN: val_batch.applicant_ids,
                "y_true": labels["validation"].astype(int),
                "probability": validation_probabilities,
                "prediction": (validation_probabilities >= threshold).astype(int),
            }
        ).to_csv(validation_predictions_path, index=False, float_format="%.17g")
        pd.DataFrame(
            {
                ID_COLUMN: test_batch.applicant_ids,
                "y_true": labels["test"].astype(int),
                "probability": test_probabilities,
                "prediction": (test_probabilities >= threshold).astype(int),
            }
        ).to_csv(test_predictions_path, index=False, float_format="%.17g")

        training_date = utc_now()
        model_artifact = artifact_record(model_path)
        scaler_artifact = artifact_record(scaler_path)
        evaluation = {
            "artifact_version": "1.0",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "model_hash": model_artifact["sha256"],
            "generated_at": utc_now(),
            "training_date": training_date,
            "target": {
                "name": TARGET_COLUMN,
                "positive_class": 1,
                "positive_label": "repayment difficulty",
                "probability_semantics": "P(TARGET=1)",
            },
            "seed": seed,
            "threshold": threshold,
            "split_protocol": {
                "method": "stratified train/validation/test",
                "ratios": SPLIT_RATIOS,
                "random_state": SEED,
                "fit_preprocessor_on": "train only",
                "notes": (
                    "First split 70/30; second split 50/50 of the 30% holdout. "
                    "Scaler and clipping bounds fit on TRAIN ONLY."
                ),
            },
            "splits": {
                "train": split_summary(y_train[: len(split_ids["train"])]),
                "validation": split_summary(y_val[: len(split_ids["validation"])]),
                "test": split_summary(y_test[: len(split_ids["test"])]),
            },
            "scale_pos_weight": float(pos_weight),
            "scale_pos_weight_formula": "n_neg/n_pos computed on TRAIN ONLY",
            "sequence": {
                "sequence_length": SEQUENCE_LENGTH,
                "feature_names": list(FEATURE_NAMES),
                "padding": "left",
                "mask": "1 for real steps, 0 for padding",
                "clipping": (
                    "per-feature 1st/99th percentile of TRAIN rows, then scaled "
                    "values clipped to [-5, 5]"
                ),
                "threshold_selection": "F1 maximized on VALIDATION ONLY",
                "early_stopping_metric": EARLY_STOPPING_METRIC,
            },
            "metrics": {
                "validation": validation_metrics,
                "test": test_metrics,
            },
            "metric_definitions": {
                "threshold": "Probability cutoff used to convert P(TARGET=1) into a binary prediction.",
                "roc_auc": "Area under the receiver operating characteristic curve.",
                "pr_auc": "Area under the precision-recall curve (average_precision_score).",
                "precision": "TP / (TP + FP) at the stated threshold; zero_division=0.",
                "recall": "TP / (TP + FN) at the stated threshold; zero_division=0.",
                "f1": "Harmonic mean of precision and recall at the stated threshold.",
                "confusion_matrix": "Confusion matrix with labels [0, 1] at the stated threshold.",
                "predicted_positive_rate": "Share of rows predicted positive at the stated threshold.",
                "observed_positive_rate": "Share of rows with TARGET=1.",
            },
            "artifacts": {
                "model": {
                    **model_artifact,
                    "format": "PyTorch state_dict",
                },
                "scaler": {
                    **scaler_artifact,
                    "format": "JSON scaler parameters fit on TRAIN ONLY",
                },
                "validation_predictions": artifact_record(validation_predictions_path),
                "test_predictions": artifact_record(test_predictions_path),
            },
            "library_versions": library_versions(),
            "training_elapsed_seconds": 0.0,
            "baseline_reference": BASELINE_REFERENCE,
            "baseline_comparison": compare_to_baseline(test_metrics),
        }
        elapsed = time.perf_counter() - started
        evaluation["training_elapsed_seconds"] = float(elapsed)
        evaluation_path = output_dir / "evaluation_results.json"
        evaluation_path.write_text(
            json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        metadata = {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "model_hash": model_artifact["sha256"],
            "weights_sha256": model_artifact["sha256"],
            "torch_version": torch.__version__,
            "seed": seed,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_names": list(FEATURE_NAMES),
            "threshold": threshold,
            "training_date": training_date,
            "split_description": (
                "stratified 70/15/15, seed 42, identical applicant ids to XGBoost"
            ),
            "target": {
                "name": TARGET_COLUMN,
                "positive_class": 1,
                "positive_label": "repayment difficulty",
                "probability_semantics": "P(TARGET=1)",
            },
        }
        metadata_path = output_dir / "model_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        current_heap, peak_heap = tracemalloc.get_traced_memory()
        windows_peak = peak_working_set_bytes()
        memory = {
            "python_tracemalloc_current_mb": round(current_heap / 1024**2, 2),
            "python_tracemalloc_peak_mb": round(peak_heap / 1024**2, 2),
            "windows_peak_working_set_mb": (
                round(windows_peak / 1024**2, 2) if windows_peak is not None else None
            ),
        }
        tensor_shapes = {
            "train_sequences": list(train_batch.sequences.shape),
            "train_mask": list(train_batch.mask.shape),
            "validation_sequences": list(val_batch.sequences.shape),
            "validation_mask": list(val_batch.mask.shape),
            "test_sequences": list(test_batch.sequences.shape),
            "test_mask": list(test_batch.mask.shape),
        }
        no_history_counts = {
            "train": len(train_batch.no_history_ids),
            "validation": len(val_batch.no_history_ids),
            "test": len(test_batch.no_history_ids),
        }
        build_stats = {
            "train": train_stats.__dict__,
            "validation": val_stats.__dict__,
            "test": test_stats.__dict__,
        }
        training_metadata = {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "training_date": training_date,
            "params": {
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "epochs_requested": epochs,
                "epochs_completed": len(epoch_history),
                "patience": patience,
                "seed": seed,
                "max_applicants": max_applicants,
                "chunksize": chunksize,
            },
            "pos_weight": float(pos_weight),
            "epoch_history": epoch_history,
            "threshold": threshold,
            "tensor_shapes": tensor_shapes,
            "no_history_counts": no_history_counts,
            "build_stats": build_stats,
            "memory": memory,
            "elapsed_seconds": float(elapsed),
            "model_metadata_artifact": artifact_record(metadata_path),
            "evaluation_artifact": artifact_record(evaluation_path),
            "library_versions": library_versions(),
        }
        training_metadata_path = output_dir / "training_metadata.json"
        training_metadata_path.write_text(
            json.dumps(training_metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary = {
            "output_dir": str(output_dir),
            "torch_version": torch.__version__,
            "tensor_shapes": tensor_shapes,
            "epoch_history": epoch_history,
            "threshold": threshold,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "no_history_counts": no_history_counts,
            "memory": memory,
            "elapsed_seconds": float(elapsed),
        }
        return {"evaluation": evaluation, "summary": summary}
    finally:
        tracemalloc.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a small local CPU LSTM.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--installments-path", type=Path, default=DEFAULT_INSTALLMENTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument("--max-applicants", type=int)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    result = train_lstm(
        data_path=args.data_path,
        installments_path=args.installments_path,
        output_dir=args.output_dir,
        chunksize=args.chunksize,
        max_applicants=args.max_applicants,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
