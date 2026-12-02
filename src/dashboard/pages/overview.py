from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import data_access
from dashboard.components.prediction_view import render_simulated_label
from dashboard.components.theme import BLUE, RED, TEAL, style_chart
from dashboard.components.ui import (
    render_metric_grid,
    render_page_header,
    render_section_heading,
    render_status,
)

_RISK_COLORS = {"LOW": TEAL, "MEDIUM": BLUE, "HIGH": RED}


def _render_risk_distribution(summary: dict[str, Any]) -> None:
    distribution = summary.get("risk_distribution")
    if not isinstance(distribution, dict) or not any(distribution.values()):
        render_status(
            "No saved prediction records are available for this split.",
            "Risk distribution will appear when the API supplies prediction records.",
        )
        return

    order = [category for category in ("LOW", "MEDIUM", "HIGH") if category in distribution]
    chart_data = pd.DataFrame(
        [
            {"Risk category": category, "Prediction records": distribution[category]}
            for category in order
        ]
    )
    fig = px.bar(
        chart_data,
        x="Risk category",
        y="Prediction records",
        color="Risk category",
        category_orders={"Risk category": order},
        color_discrete_map=_RISK_COLORS,
        text="Prediction records",
        title=f"Risk categories · {summary['prediction_split'].title()} split",
    )
    fig.update_layout(showlegend=False, yaxis_title="Saved prediction records")
    fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>%{y:,} records<extra></extra>")
    style_chart(fig, height=330)
    st.plotly_chart(fig, width="stretch")


def _render_evaluation(results: pd.DataFrame) -> None:
    if results.empty:
        render_status("No evaluation metrics were produced for this split.")
        return
    display = results.loc[:, ["model", "metric", "value"]].copy()
    display["value"] = display["value"].map(
        lambda value: f"{value:.1%}" if pd.notna(value) else "N/A"
    )
    st.dataframe(
        display.rename(columns={"model": "Model", "metric": "Metric", "value": "Score"}),
        width="stretch",
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model", width="small"),
            "Metric": st.column_config.TextColumn("Metric", width="medium"),
            "Score": st.column_config.TextColumn("Score", width="small"),
        },
    )


def _render_confusion_matrix(confusion: object, provenance: dict[str, Any]) -> None:
    if not isinstance(confusion, dict):
        render_status("No confusion matrix was produced for this evaluation.")
        return
    matrix = pd.DataFrame(
        [
            {
                "Actual class": "No defined repayment difficulty",
                "Predicted: no difficulty": confusion.get("tn"),
                "Predicted: repayment difficulty": confusion.get("fp"),
            },
            {
                "Actual class": "Repayment difficulty",
                "Predicted: no difficulty": confusion.get("fn"),
                "Predicted: repayment difficulty": confusion.get("tp"),
            },
        ]
    )
    st.dataframe(matrix, width="stretch", hide_index=True)
    threshold = confusion.get("threshold", provenance.get("threshold"))
    threshold_label = f"{threshold:.3g}" if isinstance(threshold, (int, float)) else "not recorded"
    st.caption(f"Actual classes are rows; model predictions are columns. Saved probability threshold: {threshold_label}.")


def render_overview() -> None:
    render_page_header(
        "Credit Risk Overview",
        "A concise view of the available application portfolio, saved risk indicators, and model evaluation.",
    )
    mock_mode = data_access.is_mock_mode()
    if mock_mode:
        st.warning(
            "Synthetic mock mode: application records, predictions, and evaluation values are illustrative and are not real outcomes or trained-model results."
        )

    # API reachability and artifact readiness are separate states.
    health: dict[str, Any] | None = None
    try:
        health = data_access.get_api_health()
    except data_access.DataAccessError:
        pass

    health_columns = st.columns(3, gap="medium")
    source_name = "Synthetic provider" if mock_mode else "API connection"
    health_values = (
        (source_name, "Ready" if mock_mode and health is not None else "Unavailable" if health is None else "Connected"),
        (
            "Synthetic applications" if mock_mode else "Application data",
            "Status unavailable"
            if health is None
            else "Available"
            if health.get("data_available") is True
            else "Unavailable",
        ),
        (
            "Demo outputs" if mock_mode else "Model artifacts",
            "Status unavailable"
            if health is None
            else "Loaded"
            if health.get("model_loaded") is True
            else "Unavailable",
        ),
    )
    for column, (label, value) in zip(health_columns, health_values):
        with column:
            st.markdown(f"**{label}**")
            st.markdown(value)

    st.divider()
    metrics: dict[str, Any] | None = None
    try:
        with st.spinner("Loading portfolio summary..."):
            # This existing adapter combines application count and prediction summary.
            metrics = data_access.get_overview_metrics()
    except data_access.DataAccessError:
        render_status(
            "Portfolio summary is unavailable.",
            "Application and prediction totals could not be retrieved. Check that both sources are available in the local API. No values are substituted.",
            kind="warning",
        )

    render_section_heading(
        "Portfolio summary",
        "Prediction counts and risk bands describe saved model output, not every application in the dataset.",
    )
    if metrics is not None:
        summary = metrics
        distribution = summary["risk_distribution"]
        prediction_count = summary["prediction_count"]
        render_metric_grid(
            [
                (
                    "Applications available",
                    f"{metrics['total_applications']:,}",
                    "Synthetic applicant records for demonstration." if mock_mode else "Application records available through the API.",
                ),
                (
                    f"{summary['prediction_split'].title()} prediction records",
                    f"{prediction_count:,}",
                    "Synthetic illustrative predictions; not trained-model output." if mock_mode else "Rows represented in the saved prediction artifact; not the full application dataset.",
                ),
                (
                    "Low-risk predictions",
                    f"{distribution['LOW']:,}",
                    "Saved records in the current artifact's LOW model band.",
                ),
                (
                    "High-risk predictions",
                    f"{distribution['HIGH']:,}",
                    "Saved records in the current artifact's HIGH model band.",
                ),
            ]
        )
        bands = summary["risk_bands"]
        st.caption(
            f"Source: `{summary['source']}`. "
            + ("Synthetic illustrative bands: " if mock_mode else "Provisional model bands: ")
            + "LOW < "
            f"{bands['low_upper']:.0%}, MEDIUM < {bands['medium_upper']:.0%}, "
            "HIGH otherwise. These categories are not lending decisions."
        )
        st.divider()
        render_section_heading(
            "Risk overview",
            f"Saved {summary['prediction_split']} prediction records are a subset of the available application portfolio.",
        )
        risk_column, outcomes_column = st.columns(2, gap="large")
        with risk_column:
            render_section_heading("Risk distribution")
            _render_risk_distribution(summary)
        with outcomes_column:
            render_section_heading("Predicted outcomes")
            outcomes = summary["predicted_outcomes"]
            outcome_data = pd.DataFrame(
                [
                    {"Model outcome": "No defined repayment difficulty", "Records": outcomes["no_defined_repayment_difficulty"]},
                    {"Model outcome": "Repayment difficulty", "Records": outcomes["repayment_difficulty"]},
                ]
            )
            st.dataframe(outcome_data, width="stretch", hide_index=True)
            threshold = summary["decision_threshold"]
            threshold_label = f"{threshold:.2f}" if threshold is not None else "unavailable"
            st.caption(
                f"Counts use the saved model threshold ({threshold_label}). These are model classifications, not credit decisions."
            )

    st.divider()
    render_section_heading(
        "Pipeline status",
        "Counts describe the simulated streaming lake; no values are substituted when it cannot be read.",
    )
    render_simulated_label("replayed historical applications, not live loan requests.")
    try:
        pipeline = data_access.get_pipeline_status()
    except data_access.DataAccessError:
        render_status(
            "Pipeline status is unavailable.",
            "The API could not supply pipeline counts. No cached or illustrative values are shown.",
            kind="warning",
        )
    else:
        if pipeline.status != "available":
            render_status(
                "Pipeline status is unavailable.",
                pipeline.message
                or "The API reported that pipeline data is not available.",
                kind="warning",
            )
        else:
            render_metric_grid(
                [
                    ("Raw events", f"{pipeline.raw_count:,}", "JSON objects under raw/date=*." ),
                    (
                        "Processed parquet",
                        f"{pipeline.processed_count:,}",
                        "Parquet objects under processed/date=*.",
                    ),
                    (
                        "Rejected events",
                        f"{pipeline.rejected_count:,}",
                        "JSON objects under rejected/date=*.",
                    ),
                    (
                        "Errors",
                        f"{pipeline.error_count:,}",
                        "Rejected events recorded in the simulated streaming lake.",
                    ),
                    (
                        "Stored predictions",
                        "not available"
                        if pipeline.predictions_count is None
                        else f"{pipeline.predictions_count:,}",
                        "Replayed events scored by the prediction scorer.",
                    ),
                ],
                columns=5,
            )
            last_event = pipeline.last_event_timestamp or "not recorded"
            st.caption(
                f"Source: `{pipeline.source}` (simulated streaming). "
                f"Last event: {last_event}. "
                f"Generated: {pipeline.generated_at}."
            )

    st.divider()
    render_section_heading("Model and evaluation health")
    evaluation_split = metrics["prediction_split"] if metrics else "test"
    results: pd.DataFrame | None = None
    try:
        with st.spinner("Loading saved evaluation metrics..."):
            results = data_access.get_model_evaluation_results(evaluation_split)
    except data_access.DataAccessError:
        render_status(
            "Evaluation metrics are unavailable.",
            "No cached or illustrative scores are shown.",
            kind="warning",
        )
    if results is not None:
        split_label = results.attrs.get("split", evaluation_split)
        if results.empty:
            evaluation_state = "No metrics were produced"
        elif mock_mode:
            evaluation_state = "No trained-model evaluation metrics available"
        else:
            evaluation_state = "Saved evaluation metrics available"
        st.caption(f"{str(split_label).title()} split · {evaluation_state}")
        _render_evaluation(results)
        provenance = results.attrs.get("provenance", {})
        available_models = sorted(
            {
                str(model_name)
                for model_name in results.get("model", pd.Series(dtype=str)).dropna()
            }
        )
        if available_models:
            st.caption(f"Evaluation available for: {', '.join(available_models)}.")
        if provenance.get("lstm_available") is False:
            st.caption(
                "No trained LSTM evaluation metrics are available in synthetic mock mode."
                if mock_mode
                else "LSTM evaluation: not available from this XGBoost-only endpoint. "
                "See the Model Comparison page for XGBoost vs LSTM on the same test applicants. "
                "These XGBoost metrics cover the whole test split; the comparison keeps only "
                "test applicants with installment history, so its XGBoost values differ slightly."
            )
        confusion = results.attrs.get("confusion_matrix")
        if isinstance(confusion, dict):
            with st.expander("Confusion matrix"):
                _render_confusion_matrix(confusion, provenance)
    else:
        provenance = {}

    render_section_heading("Model metadata")
    try:
        model = data_access.get_model_info()
    except data_access.DataAccessError:
        render_status(
            "Model metadata is unavailable.",
            "The other Overview sections remain available when their data sources respond.",
            kind="warning",
        )
        return
    thresholds = model.get("thresholds", {})
    metadata = {
        "Model": model.get("model_name"),
        "Version": model.get("model_version"),
        "Artifact hash": model.get("model_hash"),
        "Training date": model.get("training_date"),
        "Evaluation split": results.attrs.get("split") if results is not None else None,
        "Evaluation generated": provenance.get("generated_at"),
        "Decision threshold": thresholds.get("decision_threshold"),
        "Risk bands": thresholds.get("risk_bands"),
    }
    with st.expander("View metadata and evaluation provenance"):
        st.json(metadata)

    st.divider()
    render_section_heading("Continue your review")
    st.caption(
        "Use the sidebar to explore application records, review model performance, or open the AI Assistant."
    )
