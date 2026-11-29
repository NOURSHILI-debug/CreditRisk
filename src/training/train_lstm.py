from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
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
    BuildStats,
    SequenceBatch,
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
CHECKPOINT_NAME = "checkpoint.pt"
LOG_NAME = "train_lstm_full.log"
CACHE_DIR_NAME = "cache"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(output_dir: Path) -> logging.Logger:
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_lstm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_dir / LOG_NAME, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def cache_paths(output_dir: Path) -> dict[str, dict[str, Path]]:
    cache_dir = Path(output_dir) / CACHE_DIR_NAME
    names = ("train", "validation", "test")
    return {
        name: {
            "sequences": cache_dir / f"{name}_sequences.npy",
            "mask": cache_dir / f"{name}_mask.npy",
            "applicant_ids": cache_dir / f"{name}_applicant_ids.npy",
            "no_history_ids": cache_dir / f"{name}_no_history_ids.npy",
            "stats": cache_dir / f"{name}_stats.json",
        }
        for name in names
    }


def _file_stat(path: Path) -> dict[str, int]:
    stat = Path(path).stat()
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def cache_fingerprint(
    data_path: Path,
    installments_path: Path,
    split_ids: dict[str, np.ndarray],
    *,
    sequence_length: int,
    chunksize: int,
    seed: int,
) -> dict[str, object]:
    digest = hashlib.sha256()
    for name in ("train", "validation", "test"):
        digest.update(name.encode("utf-8"))
        digest.update(np.sort(np.asarray(split_ids[name], dtype=np.int64)).tobytes())
    return {
        "data": _file_stat(data_path),
        "installments": _file_stat(installments_path),
        "id_digest": digest.hexdigest(),
        "sequence_length": int(sequence_length),
        "feature_names": list(FEATURE_NAMES),
        "chunksize": int(chunksize),
        "seed": int(seed),
    }


def save_batch_cache(
    output_dir: Path,
    name: str,
    batch: SequenceBatch,
    stats: BuildStats,
) -> None:
    paths = cache_paths(output_dir)[name]
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["sequences"], batch.sequences)
    np.save(paths["mask"], batch.mask)
    np.save(paths["applicant_ids"], batch.applicant_ids)
    np.save(paths["no_history_ids"], np.asarray(batch.no_history_ids, dtype=np.int64))
    paths["stats"].write_text(
        json.dumps(stats.__dict__, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_batch_cache(output_dir: Path, name: str) -> tuple[SequenceBatch, BuildStats]:
    paths = cache_paths(output_dir)[name]
    batch = SequenceBatch(
        sequences=np.load(paths["sequences"]),
        mask=np.load(paths["mask"]),
        applicant_ids=np.load(paths["applicant_ids"]),
        no_history_ids=[int(value) for value in np.load(paths["no_history_ids"])],
    )
    stats = BuildStats(
        **json.loads(paths["stats"].read_text(encoding="utf-8"))
    )
    return batch, stats


def build_or_load_batches(
    output_dir: Path,
    installments_path: Path,
    split_ids: dict[str, np.ndarray],
    *,
    data_path: Path,
    chunksize: int,
    seed: int,
    logger: logging.Logger,
    rebuild_cache: bool = False,
) -> tuple[dict[str, SequenceBatch], dict[str, BuildStats], dict[str, Any]]:
    output_dir = Path(output_dir)
    cache_dir = output_dir / CACHE_DIR_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    scaler_path = output_dir / "scaler.json"
    fingerprint = cache_fingerprint(
        data_path,
        installments_path,
        split_ids,
        sequence_length=SEQUENCE_LENGTH,
        chunksize=chunksize,
        seed=seed,
    )
    paths = cache_paths(output_dir)
    assembly_started = time.perf_counter()
    valid = False
    if manifest_path.is_file() and scaler_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid = manifest.get("fingerprint") == fingerprint and all(
            path.is_file()
            for split_paths in paths.values()
            for path in split_paths.values()
        )
    if valid and not rebuild_cache:
        logger.info("Using cached sequence tensors from %s", cache_dir)
        load_started = time.perf_counter()
        batches = {}
        stats = {}
        for name in ("train", "validation", "test"):
            batches[name], stats[name] = load_batch_cache(output_dir, name)
            logger.info(
                "cached %s sequences=%s mask=%s no_history=%d",
                name,
                list(batches[name].sequences.shape),
                list(batches[name].mask.shape),
                len(batches[name].no_history_ids),
            )
        logger.info("cache_load_seconds=%.2f", time.perf_counter() - load_started)
        return batches, stats, load_scaler(scaler_path)

    logger.info("Building full sequence tensors in chunks from %s", installments_path)
    batches = {}
    stats = {}
    train_batch, stats["train"], scaler = build_sequences(
        installments_path,
        split_ids["train"],
        sequence_length=SEQUENCE_LENGTH,
        chunksize=chunksize,
        fit_scaler=True,
        scaler_path=scaler_path,
        source_split="train",
        seed=seed,
    )
    batches["train"] = train_batch
    assert scaler is not None
    for name, source_split in (("validation", "validation"), ("test", "test")):
        batches[name], stats[name], _ = build_sequences(
            installments_path,
            split_ids[name],
            sequence_length=SEQUENCE_LENGTH,
            chunksize=chunksize,
            scaler_params=scaler,
            source_split=source_split,
            seed=seed,
        )
    for name in ("train", "validation", "test"):
        save_batch_cache(output_dir, name, batches[name], stats[name])
        logger.info(
            "built %s sequences=%s mask=%s no_history=%d",
            name,
            list(batches[name].sequences.shape),
            list(batches[name].mask.shape),
            len(batches[name].no_history_ids),
        )
    assembly_seconds = time.perf_counter() - assembly_started
    _, peak_heap = tracemalloc.get_traced_memory()
    windows_peak = peak_working_set_bytes()
    assembly_info = {
        "seconds": float(assembly_seconds),
        "python_tracemalloc_peak_mb": round(peak_heap / 1024**2, 2),
        "windows_peak_working_set_mb": (
            round(windows_peak / 1024**2, 2) if windows_peak is not None else None
        ),
    }
    logger.info(
        "sequence_assembly_seconds=%.2f python_tracemalloc_peak_mb=%.2f "
        "windows_peak_working_set_mb=%s",
        assembly_seconds,
        assembly_info["python_tracemalloc_peak_mb"],
        assembly_info["windows_peak_working_set_mb"],
    )
    manifest = {
        "fingerprint": fingerprint,
        "assembly": assembly_info,
        "splits": {
            name: {
                "sequences": list(batches[name].sequences.shape),
                "mask": list(batches[name].mask.shape),
                "stats": stats[name].__dict__,
            }
            for name in ("train", "validation", "test")
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return batches, stats, scaler


def capture_rng_state(generator: torch.Generator) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
    }


def restore_rng_state(state: dict[str, Any], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])


def save_checkpoint(
    path: Path,
    *,
    model: MaskedLSTM,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    best_epoch: int,
    best_state: dict[str, torch.Tensor],
    epoch_history: list[dict[str, Any]],
    rng_state: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": int(epoch),
            "best_score": float(best_score),
            "best_epoch": int(best_epoch),
            "best_state": best_state,
            "epoch_history": epoch_history,
            "rng_state": rng_state,
        },
        path,
    )


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def validate_model_metadata(metadata: dict[str, Any]) -> bool:
    required = {
        "model_name",
        "model_version",
        "model_hash",
        "weights_sha256",
        "torch_version",
        "seed",
        "sequence_length",
        "feature_names",
        "threshold",
        "training_date",
        "split_description",
        "target",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"model metadata missing keys: {missing}")
    target = metadata["target"]
    if metadata["model_name"] != "LSTM":
        raise ValueError("model_name must be LSTM")
    if target.get("name") != TARGET_COLUMN:
        raise ValueError(f"target.name must be {TARGET_COLUMN}")
    if target.get("probability_semantics") != "P(TARGET=1)":
        raise ValueError("probability_semantics must be P(TARGET=1)")
    if metadata.get("weights_sha256") != metadata.get("model_hash"):
        raise ValueError("weights_sha256 must match model_hash")
    return True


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
    generator: torch.Generator | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    dataset = TensorDataset(
        torch.from_numpy(sequences.astype(np.float32, copy=False)),
        torch.from_numpy(mask.astype(np.float32, copy=False)),
        torch.from_numpy(labels.astype(np.float32, copy=False)),
    )
    if generator is None and shuffle:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def evaluate_loss(
    model: MaskedLSTM,
    loader: DataLoader[Any],
    criterion: nn.Module,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for sequences, mask, targets in loader:
            logits = model(sequences, mask)
            losses.append(float(criterion(logits, targets)))
    return float(np.mean(losses)) if losses else 0.0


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
    resume: bool = False,
    rebuild_cache: bool = False,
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
    logger = setup_logger(output_dir)
    logger.info(
        "starting train_lstm epochs=%d patience=%d seed=%d resume=%s rebuild_cache=%s",
        epochs,
        patience,
        seed,
        resume,
        rebuild_cache,
    )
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
        batches, batch_stats, scaler = build_or_load_batches(
            output_dir,
            installments_path,
            split_ids,
            data_path=data_path,
            chunksize=chunksize,
            seed=seed,
            logger=logger,
            rebuild_cache=rebuild_cache,
        )
        train_batch = batches["train"]
        val_batch = batches["validation"]
        test_batch = batches["test"]
        train_stats = batch_stats["train"]
        val_stats = batch_stats["validation"]
        test_stats = batch_stats["test"]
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

        loader_generator = torch.Generator().manual_seed(seed)
        loaders = {
            name: make_loader(
                batch.sequences,
                batch.mask,
                labels[name],
                batch_size,
                name == "train",
                seed,
                generator=loader_generator if name == "train" else None,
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

        checkpoint_path = output_dir / CHECKPOINT_NAME
        best_state = copy.deepcopy(model.state_dict())
        best_score = -float("inf")
        best_epoch = 0
        epoch_history: list[dict[str, Any]] = []
        start_epoch = 0
        resumed_from_checkpoint = False
        if resume and checkpoint_path.is_file():
            checkpoint = load_checkpoint(checkpoint_path)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = int(checkpoint["epoch"])
            best_score = float(checkpoint["best_score"])
            best_epoch = int(checkpoint["best_epoch"])
            best_state = checkpoint["best_state"]
            epoch_history = list(checkpoint["epoch_history"])
            restore_rng_state(checkpoint["rng_state"], loader_generator)
            resumed_from_checkpoint = True
            logger.info(
                "resumed from checkpoint epoch=%d best_epoch=%d best_score=%.6f",
                start_epoch,
                best_epoch,
                best_score,
            )
        elif resume:
            logger.warning("resume requested but no checkpoint found at %s", checkpoint_path)

        if start_epoch >= epochs:
            logger.info(
                "checkpoint already completed %d of %d requested epochs",
                start_epoch,
                epochs,
            )
        for epoch in range(start_epoch, epochs):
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
            validation_loss = evaluate_loss(model, loaders["validation"], criterion)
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
                    "validation_loss": validation_loss,
                    "validation_pr_auc": validation_probe["pr_auc"],
                    "validation_roc_auc": validation_probe["roc_auc"],
                    "seconds": float(duration),
                    "improved": bool(improved),
                }
            )
            logger.info(
                "epoch=%d train_loss=%.6f validation_loss=%.6f "
                "validation_roc_auc=%.6f validation_pr_auc=%.6f seconds=%.2f improved=%s",
                epoch + 1,
                float(np.mean(batch_losses)),
                validation_loss,
                validation_probe["roc_auc"],
                validation_probe["pr_auc"],
                duration,
                improved,
            )
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                best_score=best_score,
                best_epoch=best_epoch,
                best_state=best_state,
                epoch_history=epoch_history,
                rng_state=capture_rng_state(loader_generator),
            )
            if epoch + 1 - best_epoch >= max(1, patience):
                logger.info(
                    "early stopping at epoch=%d best_epoch=%d", epoch + 1, best_epoch
                )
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
        validate_model_metadata(metadata)
        logger.info(
            "validation_threshold=%.4f validation_roc_auc=%.6f validation_pr_auc=%.6f "
            "validation_f1=%.6f test_roc_auc=%.6f test_pr_auc=%.6f test_f1=%.6f",
            threshold,
            validation_metrics["roc_auc"],
            validation_metrics["pr_auc"],
            validation_metrics["f1"],
            test_metrics["roc_auc"],
            test_metrics["pr_auc"],
            test_metrics["f1"],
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
                "resume": resume,
                "resumed_from_checkpoint": resumed_from_checkpoint,
            },
            "checkpoint": str(checkpoint_path),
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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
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
        resume=args.resume,
        rebuild_cache=args.rebuild_cache,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
