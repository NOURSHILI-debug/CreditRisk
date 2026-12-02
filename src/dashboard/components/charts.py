"""Plotly figures for the dashboard. Inputs are real API payloads only."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.components.theme import BLUE, GRID, MUTED, RED, TEAL, style_chart

MODEL_COLORS = {"XGBoost": BLUE, "LSTM": TEAL}
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "precision_at_50pct_recall": "Precision @ 50% recall",
    "recall_at_top_10pct": "Recall @ top 10%",
    "brier_score": "Brier score (lower is better)",
}
HEADLINE = ("roc_auc", "pr_auc", "precision", "recall", "f1")


def comparison_frame(population_metrics: Mapping[str, Any]) -> pd.DataFrame:
    """Long table (model, metric, value) for the headline metrics."""
    rows = []
    for model_name, block in (population_metrics.get("models") or {}).items():
        metrics = block.get("metrics") or {}
        for key in HEADLINE:
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                rows.append(
                    {"Model": model_name, "Metric": METRIC_LABELS[key], "Score": float(value)}
                )
    return pd.DataFrame(rows, columns=["Model", "Metric", "Score"])


def comparison_bar_chart(frame: pd.DataFrame, title: str) -> go.Figure:
    figure = px.bar(
        frame,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text=frame["Score"].map(lambda value: f"{value:.3f}"),
        color_discrete_map=MODEL_COLORS,
        title=title,
    )
    figure.update_layout(
        xaxis_title=None,
        yaxis={"range": [0, 1.05], "title": "Score"},
        legend_title="Model",
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    return style_chart(figure, height=360)


def bootstrap_difference_chart(rows: list[Mapping[str, Any]]) -> go.Figure:
    """XGBoost - LSTM difference per metric with its 95% bootstrap interval."""
    data = [
        row
        for row in rows
        if isinstance(row.get("difference_xgboost_minus_lstm"), (int, float))
    ]
    labels = [METRIC_LABELS.get(row["metric"], row["metric"]) for row in data]
    points = [row["difference_xgboost_minus_lstm"] for row in data]
    lows = [row["difference_ci"][0] for row in data]
    highs = [row["difference_ci"][1] for row in data]
    colors = [BLUE if row.get("better_model") == "XGBoost" else TEAL for row in data]
    figure = go.Figure(
        go.Scatter(
            x=points,
            y=labels,
            mode="markers",
            marker={"size": 11, "color": colors},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [high - point for high, point in zip(highs, points)],
                "arrayminus": [point - low for point, low in zip(points, lows)],
                "color": MUTED,
            },
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color=RED, line_dash="dot")
    figure.update_layout(
        title="XGBoost minus LSTM (95% paired bootstrap interval)",
        xaxis_title="Difference (for Brier, negative favours XGBoost)",
        yaxis={"autorange": "reversed", "gridcolor": GRID},
        showlegend=False,
    )
    return style_chart(figure, height=380)


def probability_scatter(feed: pd.DataFrame) -> go.Figure | None:
    """XGBoost vs LSTM probability for replayed applicants scored by both."""
    if feed.empty:
        return None
    available = feed.loc[feed["status"].eq("available")]
    pivot = available.pivot_table(
        index="application_id",
        columns="model_name",
        values="default_risk_probability",
        aggfunc="first",
    )
    if not {"XGBoost", "LSTM"}.issubset(pivot.columns):
        return None
    pivot = pivot.dropna(subset=["XGBoost", "LSTM"]).reset_index()
    if pivot.empty:
        return None
    figure = px.scatter(
        pivot,
        x="XGBoost",
        y="LSTM",
        hover_data={"application_id": True},
        title="Replayed applicants: XGBoost vs LSTM probability",
    )
    figure.update_traces(marker={"size": 10, "color": BLUE})
    figure.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"color": MUTED, "dash": "dot"}
    )
    figure.update_layout(xaxis={"range": [0, 1]}, yaxis={"range": [0, 1]})
    return style_chart(figure, height=360)
