"""Rendering helpers for model predictions and the replayed-events feed."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import streamlit as st

from dashboard.components.ui import render_metric_grid, render_status

SIMULATED_LABEL = "Simulated streaming (historical replay)"
REASON_TEXT = {
    "no_installment_history": "no installment payment history for this applicant",
    "not_in_batch_scored_split": (
        "the LSTM was batch-scored on the held-out test split only"
    ),
    "application_not_found": "application not found in the application store",
    "lstm_scores_unavailable": "LSTM score artifact is unavailable",
}
FEED_COLUMNS = {
    "application_id": "Application",
    "model_name": "Model",
    "status": "Status",
    "default_risk_probability": "P(repayment difficulty)",
    "risk_level": "Risk band",
    "reason": "Reason",
    "event_timestamp": "Replayed event time",
    "scored_at": "Scored at (UTC)",
}


def render_simulated_label(detail: str | None = None) -> None:
    """Badge shown wherever replayed data appears."""
    text = f"**{SIMULATED_LABEL}**"
    if detail:
        text += f" - {detail}"
    st.info(text, icon=":material/replay:")


def reason_text(reason: Any) -> str:
    if reason is None or (isinstance(reason, float) and pd.isna(reason)) or not reason:
        return ""
    return REASON_TEXT.get(str(reason), str(reason))


def render_lstm_result(payload: Mapping[str, Any]) -> None:
    """LSTM block: saved held-out score, or no_prediction with its reason."""
    status = payload.get("status")
    with st.container(border=True):
        st.subheader("LSTM (installment-history sequence model)")
        st.caption(
            "Batch-scored offline on the held-out test split; served from saved "
            "scores, not computed live."
        )
        if status == "available" and isinstance(payload.get("probability"), (int, float)):
            threshold = payload.get("threshold")
            render_metric_grid(
                [
                    (
                        "LSTM P(repayment difficulty)",
                        f"{payload['probability']:.1%}",
                        "Saved LSTM score; not a lending decision.",
                    ),
                    (
                        "LSTM risk band",
                        payload.get("risk_level") or "Unavailable",
                        "Provisional band, not an approval or rejection.",
                    ),
                    (
                        "LSTM threshold",
                        f"{threshold:.2f}" if isinstance(threshold, (int, float)) else "n/a",
                        "Chosen on the validation split.",
                    ),
                ],
                columns=3,
            )
            st.caption(
                f"Model: {payload.get('model_name')} ({payload.get('model_version')}). "
                "No per-applicant explanation is available for the LSTM."
            )
            return
        if status == "no_prediction":
            render_status(
                "no_prediction (LSTM)",
                f"Reason: {reason_text(payload.get('reason'))}. "
                "The XGBoost prediction is the fallback.",
                kind="warning",
            )
            fallback = payload.get("fallback")
            if isinstance(fallback, Mapping) and isinstance(
                fallback.get("probability"), (int, float)
            ):
                st.caption(
                    f"XGBoost fallback: {fallback['probability']:.1%} "
                    f"({fallback.get('risk_level') or 'no band'})."
                )
            return
        render_status(
            "LSTM score is not available.",
            str(payload.get("message") or "The API did not return an LSTM score."),
            kind="warning",
        )


def feed_frame(items: list[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(items))
    for column in FEED_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame


def render_predictions_feed(frame: pd.DataFrame) -> None:
    if frame.empty:
        render_status(
            "No stored predictions yet.",
            "Replay events, let the Lambda process them, then run the scorer. "
            "No placeholder rows are shown.",
        )
        return
    st.dataframe(
        feed_display(frame),
        width="stretch",
        hide_index=True,
        column_config={
            "Application": st.column_config.NumberColumn(format="%d"),
            "Reason": st.column_config.TextColumn(width="medium"),
        },
    )


MISSING = "—"


def feed_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Feed rows for display: a no_prediction row shows "—", not "None"."""
    display = frame.loc[:, list(FEED_COLUMNS)].copy()
    display["reason"] = display["reason"].map(_short_reason)
    display["default_risk_probability"] = display["default_risk_probability"].map(
        lambda value: f"{float(value):.3f}" if pd.notna(value) else MISSING
    )
    display["risk_level"] = display["risk_level"].map(
        lambda value: value if isinstance(value, str) and value else MISSING
    )
    for column in ("event_timestamp", "scored_at"):
        display[column] = display[column].map(_to_second)
    return display.rename(columns=FEED_COLUMNS)


def _to_second(value: Any) -> str:
    """ISO timestamp shortened to the second so the column is not cut off."""
    if not isinstance(value, str) or not value:
        return MISSING
    return value[:19].replace("T", " ")


SHORT_REASON_TEXT = {
    "no_installment_history": "no installment history",
    "not_in_batch_scored_split": "not in scored test split",
}


def _short_reason(reason: Any) -> str:
    text = reason_text(reason)
    return SHORT_REASON_TEXT.get(str(reason), text) if text else ""


def top_features_frame(features: Any, limit: int = 8) -> pd.DataFrame:
    rows = []
    for item in (features or [])[:limit]:
        if not isinstance(item, Mapping):
            continue
        rows.append(
            {
                "Feature": item.get("raw_feature") or item.get("feature"),
                "Contribution (log-odds)": item.get("shap_value", item.get("contribution")),
                "Effect": str(item.get("effect") or "").replace("_", " "),
            }
        )
    return pd.DataFrame(rows)
