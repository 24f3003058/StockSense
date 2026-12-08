"""Pipeline tracker screen: stage status, timings, row counts, warnings and run history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.pipeline import stage_table
from ui.common import (
    STATUS_ICON,
    STATUS_WORD,
    ensure_result,
    get_store,
    page_header,
    section,
    stage_cards_html,
)


def render() -> None:
    result = ensure_result()
    page_header(
        "Pipeline",
        "Every run goes through the same eight automated steps. Each reports "
        "its status, time and rows, and lists what it changed or doubted.",
    )

    st.markdown(stage_cards_html(result), unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    noted = sum(1 for s in result.stages if s.warnings)
    c1.metric(
        "Last run",
        {"success": "Done", "warning": "Done"}.get(result.status, result.status.title()),
        delta=f"{noted} step(s) with notes" if noted else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    c2.metric(
        "Total time",
        "Reused" if result.reused else f"{result.duration_s:.2f} s",
        help="Reused = same files and settings as an earlier run, so the saved result "
        "was shown instantly."
        if result.reused
        else None,
        border=True,
    )
    clean = next(s for s in result.stages if s.name == "clean")
    c3.metric(
        "Sales rows used",
        f"{clean.rows_out:,}" if clean.rows_out else "-",
        delta=(
            f"-{clean.rows_in - clean.rows_out:,} removed"
            if clean.rows_in and clean.rows_out is not None
            else None
        ),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    c4.metric("Products", f"{result.report.get('items', 0):,}", border=True)

    if not result.ok:
        failed = next(s for s in result.stages if s.status == "failed")
        st.error(f"Stage '{failed.label}' failed: {failed.error}")
        if result.using_previous:
            st.info("Your previous good results are still shown on the other screens.")

    left, right = st.columns([1.6, 1])
    with left, st.container(border=True):
        section("Step by step")
        table = stage_table(result)[
            ["stage", "status", "seconds", "rows_in", "rows_out", "warnings"]
        ]
        table["status"] = table["status"].map(
            lambda s: f"{STATUS_ICON.get(s, '')} {STATUS_WORD.get(s, s)}"
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "stage": "Step",
                "status": "Status",
                "seconds": st.column_config.NumberColumn("Seconds", format="%.2f"),
                "rows_in": st.column_config.NumberColumn("Rows in", format="%d"),
                "rows_out": st.column_config.NumberColumn("Rows out", format="%d"),
                "warnings": st.column_config.NumberColumn("Notes", format="%d"),
            },
        )
    with right, st.container(border=True):
        section("What the steps noticed")
        with_warn = [s for s in result.stages if s.warnings]
        if not with_warn:
            st.success("Nothing unusual.")
        for s in with_warn:
            with st.expander(f"{STATUS_ICON[s.status]} {s.label} · {len(s.warnings)} note(s)"):
                for w in s.warnings:
                    st.markdown(f"- {w}")

    reports = result.outputs.get("clean_reports") or {}
    if reports.get("sales"):
        with st.expander("Column mapping used (check that each column was read correctly)"):
            rep = reports["sales"]
            st.dataframe(
                pd.DataFrame(
                    {
                        "your column": list(rep["column_mapping"]),
                        "read as": [v.replace("_", " ") for v in rep["column_mapping"].values()],
                        "confidence": [
                            rep["mapping_confidence"].get(k) for k in rep["column_mapping"]
                        ],
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "confidence": st.column_config.ProgressColumn(
                        min_value=0, max_value=1, format="%.2f"
                    )
                },
            )
            if rep["unmapped_columns"]:
                st.caption("Ignored columns: " + ", ".join(map(str, rep["unmapped_columns"])))

    store = get_store()
    hist = store.recent_runs(25)
    with st.container(border=True):
        section(
            "Run history",
            "The last 25 runs on this server. Reused = same files and "
            "settings, so the saved result was shown instantly.",
        )
        if hist.empty:
            st.info("No runs recorded yet.")
            return
        view = hist[
            [
                "started_at",
                "status",
                "source",
                "items",
                "duration_s",
                "reused",
                "health_score",
                "capital_blocked_dead",
                "revenue_at_risk",
                "failed_stage",
            ]
        ].copy()
        view["started_at"] = pd.to_datetime(view["started_at"]).dt.strftime("%d %b %Y, %H:%M")
        view["status"] = view["status"].map(lambda s: STATUS_WORD.get(s, s))
        view["reused"] = view["reused"].astype(bool)
        view["failed_stage"] = view["failed_stage"].fillna("")
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=280,
            column_config={
                "started_at": "When",
                "status": "Result",
                "source": "Files",
                "items": "Products",
                "duration_s": st.column_config.NumberColumn("Seconds", format="%.2f"),
                "reused": "Reused",
                "health_score": st.column_config.NumberColumn("Health", format="%.0f"),
                "capital_blocked_dead": st.column_config.NumberColumn(
                    "Dead stock (Rs)", format="%.0f"
                ),
                "revenue_at_risk": st.column_config.NumberColumn(
                    "Sales at risk (Rs)", format="%.0f"
                ),
                "failed_stage": "Stopped at",
            },
        )
        when = dict(zip(hist["run_id"], view["started_at"]))
        with st.expander("Steps of an earlier run"):
            pick = st.selectbox(
                "Run",
                hist["run_id"],
                format_func=lambda rid: (
                    f"{when[rid]} · {STATUS_WORD.get(hist.set_index('run_id').loc[rid, 'status'])}"
                ),
            )
            if pick:
                stg = store.stages(pick)
                if not stg.empty:
                    stg["warnings"] = stg["warnings"].map(len)
                    st.dataframe(
                        stg.drop(columns=["id", "run_id", "position"], errors="ignore"),
                        hide_index=True,
                        width="stretch",
                    )
