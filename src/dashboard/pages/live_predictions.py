"""Predictions feed for replayed events + live pipeline status."""

from __future__ import annotations

import streamlit as st

from dashboard import data_access
from dashboard.components.charts import probability_scatter
from dashboard.components.prediction_view import (
    feed_frame,
    render_predictions_feed,
    render_simulated_label,
)
from dashboard.components.ui import (
    render_metric_grid,
    render_page_header,
    render_section_heading,
    render_status,
)


def render_pipeline_status() -> None:
    """Live counts from S3 (or the local lake) via GET /pipeline/status."""
    try:
        pipeline = data_access.get_pipeline_status()
    except data_access.DataAccessError:
        render_status(
            "Pipeline status is unavailable.",
            "The API could not supply pipeline counts. No cached or illustrative values are shown.",
            kind="warning",
        )
        return
    if pipeline.status != "available":
        render_status(
            "Pipeline status is unavailable.",
            pipeline.message or "The API reported that pipeline data is not available.",
            kind="warning",
        )
        return
    render_metric_grid(
        [
            ("Raw events", f"{pipeline.raw_count:,}", "Valid events written by the consumer to raw/."),
            ("Processed (Lambda)", f"{pipeline.processed_count:,}", "Parquet written by the Lambda to processed/."),
            (
                "Stored predictions",
                "not available" if pipeline.predictions_count is None else f"{pipeline.predictions_count:,}",
                "Events scored by the prediction scorer (predictions/).",
            ),
            ("Rejected (DLQ)", f"{pipeline.rejected_count:,}", "Invalid events in rejected/ (also sent to the DLQ topic)."),
        ]
    )
    st.caption(
        f"Last replayed event time: {pipeline.last_event_timestamp or 'not recorded'} · "
        f"status generated {pipeline.generated_at}"
    )


def render_live_predictions() -> None:
    render_page_header(
        "Live Predictions & Pipeline",
        "Replayed application events flow Kafka -> S3 raw -> Lambda -> processed -> scorer -> stored predictions.",
    )
    render_simulated_label(
        "historical Home Credit applications are replayed through Kafka (Redpanda); "
        "they are not live loan requests."
    )
    if data_access.is_mock_mode():
        render_status(
            "Mock mode does not supply pipeline data or stored predictions.",
            "Switch the data source to the real API.",
            kind="warning",
        )
        return

    render_section_heading("Pipeline status")
    render_pipeline_status()
    st.divider()

    render_section_heading(
        "Stored predictions for replayed events",
        "One row per event and model. LSTM rows show no_prediction when the applicant has no saved held-out score.",
    )
    controls = st.columns([1, 1, 2])
    with controls[0]:
        model_label = st.selectbox("Model", ["Both", "XGBoost", "LSTM"], key="feed_model")
    with controls[1]:
        limit = st.selectbox("Rows", [50, 100, 200, 500], key="feed_limit")
    with controls[2]:
        id_text = st.text_input("Application ID (optional)", key="feed_application_id")
    application_id = data_access.parse_application_id(id_text) if id_text.strip() else None
    if id_text.strip() and application_id is None:
        render_status("Enter a positive integer application ID.", kind="warning")
        return
    model = None if model_label == "Both" else model_label.lower()
    try:
        payload = data_access.get_stored_predictions(
            limit, model=model, application_id=application_id
        )
    except data_access.DataAccessError as error:
        render_status("Stored predictions are unavailable.", str(error), kind="warning")
        return

    frame = feed_frame(payload.get("items") or [])
    st.caption(
        f"{payload.get('label')}. Events scored: {payload.get('event_count', 0):,}; "
        f"records matching: {payload.get('total_records', 0):,}; "
        f"storage: {payload.get('location') or 'not reported'}."
    )
    if not frame.empty:
        xgb = frame.loc[frame["model_name"].eq("XGBoost")]
        lstm = frame.loc[frame["model_name"].eq("LSTM")]
        render_metric_grid(
            [
                ("Rows shown", f"{len(frame):,}", "Rows in this view."),
                (
                    "XGBoost scored",
                    f"{int(xgb['status'].eq('available').sum()):,}",
                    "Rows with an XGBoost probability.",
                ),
                (
                    "LSTM scored",
                    f"{int(lstm['status'].eq('available').sum()):,}",
                    "Rows with a saved LSTM score.",
                ),
                (
                    "LSTM no_prediction",
                    f"{int(lstm['status'].eq('no_prediction').sum()):,}",
                    "XGBoost is the fallback for these applicants.",
                ),
            ]
        )
    render_predictions_feed(frame)
    figure = probability_scatter(frame)
    if figure is not None:
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Points on the dotted line would mean identical scores. The models use different "
            "inputs (application form vs installment history), so disagreement is expected."
        )
    elif not frame.empty:
        st.caption("No applicant in this view has both an XGBoost and an LSTM probability.")
    with st.expander("Raw response (first rows)"):
        st.json({**{k: v for k, v in payload.items() if k != "items"}, "items": (payload.get("items") or [])[:3]})
