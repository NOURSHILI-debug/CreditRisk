"""XGBoost vs LSTM on the same held-out applicants (comparison_results.json)."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import streamlit as st

from dashboard import data_access
from dashboard.components.charts import (
    METRIC_LABELS,
    bootstrap_difference_chart,
    comparison_bar_chart,
    comparison_frame,
)
from dashboard.components.ui import (
    render_metric_grid,
    render_page_header,
    render_section_heading,
    render_status,
)

POPULATION_LABELS = {
    "history_only": "Test applicants with installment history (both models scored)",
    "all_test_applicants": "All test applicants (LSTM missing scores counted as negative)",
}


def _fmt(value: Any, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "not available"


def _bootstrap_table(rows: list[Mapping[str, Any]]) -> pd.DataFrame:
    table = []
    for row in rows:
        low, high = row.get("difference_ci") or [None, None]
        table.append(
            {
                "Metric": METRIC_LABELS.get(row["metric"], row["metric"]),
                "XGBoost": _fmt(row.get("xgboost")),
                "LSTM": _fmt(row.get("lstm")),
                "XGBoost - LSTM": _fmt(row.get("difference_xgboost_minus_lstm"), 4),
                "95% CI": f"[{_fmt(low, 4)}, {_fmt(high, 4)}]",
                "Better": row.get("better_model") or "tie",
                "Significant": "yes" if row.get("significant") else "no",
            }
        )
    return pd.DataFrame(table)


def _confusion(block: Mapping[str, Any]) -> pd.DataFrame | None:
    matrix = block.get("confusion_matrix")
    if not isinstance(matrix, Mapping):
        return None
    return pd.DataFrame(
        [
            {"Actual": "No difficulty", "Pred: no difficulty": matrix.get("tn"), "Pred: difficulty": matrix.get("fp")},
            {"Actual": "Repayment difficulty", "Pred: no difficulty": matrix.get("fn"), "Pred: difficulty": matrix.get("tp")},
        ]
    )


def render_xgb_lstm_comparison() -> None:
    render_page_header(
        "Model Comparison: XGBoost vs LSTM",
        "Both models scored the same held-out test applicants (seed 42, stratified 70/15/15 split).",
    )
    try:
        payload = data_access.get_model_comparison()
    except data_access.DataAccessError as error:
        render_status(
            "Model comparison is not available.",
            f"{error} No cached or illustrative metrics are shown.",
            kind="warning",
        )
        return

    populations = payload.get("metrics") or {}
    primary = payload.get("primary_population") or "history_only"
    wins = payload.get("bootstrap_wins") or {}
    primary_block = populations.get(primary) or {}
    models = primary_block.get("models") or {}
    xgb = (models.get("XGBoost") or {}).get("metrics") or {}
    lstm = (models.get("LSTM") or {}).get("metrics") or {}
    population = primary_block.get("population") or {}

    render_metric_grid(
        [
            (
                "Test applicants compared",
                f"{population['n_samples']:,}" if isinstance(population.get("n_samples"), int) else "not available",
                POPULATION_LABELS.get(primary),
            ),
            ("ROC-AUC  XGBoost / LSTM", f"{_fmt(xgb.get('roc_auc'))} / {_fmt(lstm.get('roc_auc'))}", "Ranking quality."),
            ("PR-AUC  XGBoost / LSTM", f"{_fmt(xgb.get('pr_auc'))} / {_fmt(lstm.get('pr_auc'))}", "Precision-recall area."),
            (
                "Bootstrap wins",
                f"XGBoost {wins.get('XGBoost', 0)} of {wins.get('total', 0)}" if wins else "not available",
                "Paired bootstrap, 1,000 resamples, same indices for both models.",
            ),
        ]
    )
    st.warning(
        "Different input data: XGBoost uses application-form features; the LSTM uses ordered "
        "installment-payment sequences. The gap does not show which model *type* is better."
    )

    choice = st.radio(
        "Population",
        [name for name in POPULATION_LABELS if name in populations],
        format_func=lambda name: POPULATION_LABELS[name],
        horizontal=True,
        key="comparison_population",
    )
    block = populations.get(choice) or {}
    frame = comparison_frame(block)
    if frame.empty:
        render_status("No headline metrics in this population.", "LSTM rank metrics are undefined when scores are missing.")
    else:
        st.plotly_chart(
            comparison_bar_chart(frame, f"Headline metrics · {POPULATION_LABELS[choice]}"),
            width="stretch",
        )
    if choice == "all_test_applicants":
        lstm_all = (block.get("models") or {}).get("LSTM") or {}
        st.caption(
            f"LSTM coverage {_fmt(lstm_all.get('coverage'), 3)}: "
            f"{lstm_all.get('n_missing_predictions', 'n/a')} test applicants have no installment history. "
            f"{lstm_all.get('missing_prediction_policy', '')}"
        )

    thresholds = {
        name: (values or {}).get("threshold") for name, values in (block.get("models") or {}).items()
    }
    st.caption(
        "Decision thresholds (chosen on validation, not test): "
        + ", ".join(f"{name} {_fmt(value, 2)}" for name, value in thresholds.items())
        + ". Threshold metrics are not operating-point matched."
    )

    columns = st.columns(2, gap="large")
    for column, name in zip(columns, ("XGBoost", "LSTM")):
        with column:
            model_block = (block.get("models") or {}).get(name) or {}
            st.markdown(f"**{name} confusion matrix** (threshold {_fmt(model_block.get('threshold'), 2)})")
            matrix = _confusion(model_block)
            if matrix is None:
                st.caption("Not available.")
            else:
                st.dataframe(matrix, width="stretch", hide_index=True)

    bootstrap = payload.get("bootstrap") or {}
    rows = bootstrap.get("metrics") or []
    n_boot = bootstrap.get("n_samples")
    render_section_heading(
        "Is the difference real?",
        f"{bootstrap.get('method', 'paired bootstrap')}; population {bootstrap.get('population')}, "
        f"n = {f'{n_boot:,}' if isinstance(n_boot, int) else 'n/a'} applicants, "
        f"{bootstrap.get('n_resamples', 'n/a')} resamples.",
    )
    if rows:
        st.plotly_chart(bootstrap_difference_chart(rows), width="stretch")
        st.dataframe(_bootstrap_table(rows), width="stretch", hide_index=True)
    else:
        render_status("Bootstrap results are not available.")

    render_section_heading("Limitations (from the comparison artifact)")
    for item in payload.get("limitations") or []:
        st.markdown(f"- {item}")
    serving = payload.get("lstm_serving") or {}
    if serving:
        st.caption(
            f"LSTM serving: {serving.get('scored_applicants', 0):,} saved test-split scores, "
            f"{serving.get('no_history_applicants', 0):,} test applicants without history -> no_prediction. "
            "Other applicants -> no_prediction (not batch-scored); XGBoost is the fallback."
        )
    with st.expander("Provenance"):
        st.json(
            {
                "source": payload.get("source"),
                "generated_at": payload.get("generated_at"),
                "seed": payload.get("seed"),
                "split_protocol": payload.get("split_protocol"),
                "models": payload.get("models"),
                "protocol": payload.get("protocol"),
            }
        )
