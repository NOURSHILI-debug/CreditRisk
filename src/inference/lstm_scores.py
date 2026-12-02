"""Serve batch-scored LSTM predictions from saved artifacts.

The LSTM was trained and batch-scored offline (``training/train_lstm.py``,
which needs torch). Serving never imports torch: it reads the saved held-out
test-split scores and the list of test applicants without installment history.

* applicant scored on the test split      -> ``available`` + probability
* test applicant without installment rows -> ``no_prediction`` (no history)
* any other applicant (train/validation)  -> ``no_prediction`` (not batch-scored)

The saved prediction file also contains the outcome label (``y_true``); only
``SK_ID_CURR`` and ``probability`` are read, so the label never enters the API.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT

ID_COLUMN = "SK_ID_CURR"
LSTM_DIR_ENV = "CREDIT_RISK_LSTM_DIR"
DEFAULT_LSTM_DIR = PROJECT_ROOT / "models" / "local_lstm_v1"
SCORES_FILE = "test_predictions.csv"
NO_HISTORY_FILE = Path("cache") / "test_no_history_ids.npy"
SCORED_SPLIT = "test"

REASON_NO_HISTORY = "no_installment_history"
REASON_NOT_SCORED = "not_in_batch_scored_split"
MESSAGES = {
    REASON_NO_HISTORY: (
        "No LSTM prediction: this applicant has no installment payment history. "
        "Use the XGBoost prediction as the fallback."
    ),
    REASON_NOT_SCORED: (
        "No LSTM prediction: the LSTM was batch-scored on the held-out test "
        "split only. Use the XGBoost prediction as the fallback."
    ),
}


def resolve_lstm_dir(value: str | Path | None = None) -> Path:
    raw = value if value is not None else os.getenv(LSTM_DIR_ENV)
    if raw is None:
        return DEFAULT_LSTM_DIR
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _risk_level(probability: float, low_upper: float, medium_upper: float) -> str:
    if probability < low_upper:
        return "LOW"
    if probability < medium_upper:
        return "MEDIUM"
    return "HIGH"


@dataclass
class LSTMScoreStore:
    """In-memory lookup of saved LSTM test-split scores."""

    model_dir: Path
    model_name: str = "LSTM"
    model_version: str = "unknown"
    threshold: float | None = None
    sequence_length: int | None = None
    error: str | None = None
    _scores: dict[int, float] = field(default_factory=dict, repr=False)
    _no_history: set[int] = field(default_factory=set, repr=False)

    @classmethod
    def load(cls, model_dir: str | Path | None = None) -> "LSTMScoreStore":
        directory = resolve_lstm_dir(model_dir)
        store = cls(model_dir=directory)
        metadata_path = directory / "model_metadata.json"
        scores_path = directory / SCORES_FILE
        if not scores_path.exists():
            store.error = "LSTM score artifact is not available."
            return store
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                store.model_name = str(metadata.get("model_name", "LSTM"))
                store.model_version = str(metadata.get("model_version", "unknown"))
                threshold = metadata.get("threshold")
                if isinstance(threshold, (int, float)) and math.isfinite(threshold):
                    store.threshold = round(float(threshold), 6)
                length = metadata.get("sequence_length")
                store.sequence_length = int(length) if length is not None else None
            frame = pd.read_csv(scores_path, usecols=[ID_COLUMN, "probability"])
            ids = pd.to_numeric(frame[ID_COLUMN], errors="raise").astype("int64")
            probabilities = pd.to_numeric(frame["probability"], errors="raise")
            if not probabilities.between(0, 1).all():
                raise ValueError("LSTM scores must be probabilities in [0, 1].")
            store._scores = dict(zip(ids.tolist(), probabilities.astype(float).tolist()))
            no_history_path = directory / NO_HISTORY_FILE
            if no_history_path.exists():
                values = np.load(no_history_path, allow_pickle=False)
                store._no_history = {int(value) for value in values.tolist()}
        except Exception as exc:  # noqa: BLE001 - surface as unavailable
            store._scores = {}
            store.error = f"LSTM score artifact could not be loaded: {exc}"
        return store

    @property
    def available(self) -> bool:
        return bool(self._scores)

    @property
    def scored_count(self) -> int:
        return len(self._scores)

    @property
    def no_history_count(self) -> int:
        return len(self._no_history)

    def has_score(self, application_id: int) -> bool:
        return int(application_id) in self._scores

    def lookup(
        self,
        application_id: int,
        *,
        low_upper: float = 0.30,
        medium_upper: float = 0.60,
    ) -> dict[str, Any]:
        """Return the saved LSTM result for one applicant (never raises)."""
        identifier = int(application_id)
        base: dict[str, Any] = {
            "application_id": identifier,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "threshold": self.threshold,
            "source": f"batch_scores:{SCORED_SPLIT}_split",
        }
        if not self.available:
            return {
                **base,
                "status": "model_unavailable",
                "probability": None,
                "risk_level": None,
                "reason": "lstm_scores_unavailable",
                "message": self.error or "LSTM scores are unavailable.",
            }
        probability = self._scores.get(identifier)
        if probability is None:
            reason = (
                REASON_NO_HISTORY
                if identifier in self._no_history
                else REASON_NOT_SCORED
            )
            return {
                **base,
                "status": "no_prediction",
                "probability": None,
                "risk_level": None,
                "reason": reason,
                "message": MESSAGES[reason],
            }
        return {
            **base,
            "status": "available",
            "probability": float(probability),
            "risk_level": _risk_level(probability, low_upper, medium_upper),
            "reason": None,
            "message": "Saved LSTM batch score for a held-out test applicant.",
        }

    def describe(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "threshold": self.threshold,
            "sequence_length": self.sequence_length,
            "scored_split": SCORED_SPLIT,
            "scored_applicants": self.scored_count,
            "no_history_applicants": self.no_history_count,
            "error": self.error,
        }
