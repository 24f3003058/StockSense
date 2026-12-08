"""Pipeline tracker screen: stage status, timings, row counts, warnings and run history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.pipeline import stage_table
from ui.common import STATUS_ICON, ensure_result, get_store, stage_cards_html, synthetic_banner


def render() -> None:
    result = ensure_result()
    st.subheader("Pipeline tracker")
    synthetic_banner()
    st.caption("Every run goes through the same eight automated stages. Each stage reports its "
               "status, time taken and rows in/out, and lists anything it changed or doubted.")

    st.markdown(stage_cards_html(result), unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Run status", result.status.title())
    c2.metric("Total time", f"{result.duration_s:.2f}s" + (" (cached)" if result.reused else ""))
    clean = next(s for s in result.stages if s.name == "clean")
    c3.metric("Sales rows used", f"{clean.rows_out:,}" if clean.rows_out else "-",
              delta=(f"-{clean.rows_in - clean.rows_out:,} removed"
                     if clean.rows_in and clean.rows_out is not None else None),
              delta_color="off")
    c4.metric("Products", f"{result.report.get('items', 0):,}")

    if not result.ok:
        failed = next(s for s in result.stages if s.status == "failed")
        st.error(f"Stage '{failed.label}' failed: {failed.error}")
        if result.using_previous:
            st.info("Your previous good results are still shown on the other screens.")

    table = stage_table(result)
    table["status"] = table["status"].map(lambda s: f"{STATUS_ICON.get(s, '')} {s}")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"seconds": st.column_config.NumberColumn(format="%.3f")})

    with_warn = [s for s in result.stages if s.warnings]
    if with_warn:
        st.markdown("**What each stage noticed**")
        for s in with_warn:
            with st.expander(f"{STATUS_ICON[s.status]} {s.label}: {len(s.warnings)} note(s)"):
                for w in s.warnings:
                    st.text(f"• {w}")

    reports = result.outputs.get("clean_reports") or {}
    if reports.get("sales"):
        with st.expander("Column mapping used (check that each column was read correctly)"):
            rep = reports["sales"]
            st.dataframe(pd.DataFrame({
                "your column": list(rep["column_mapping"]),
                "read as": [v.replace("_", " ") for v in rep["column_mapping"].values()],
                "confidence": [rep["mapping_confidence"].get(k) for k in rep["column_mapping"]],
            }), hide_index=True, width="stretch",
                column_config={"confidence": st.column_config.ProgressColumn(
                    min_value=0, max_value=1, format="%.2f")})
            if rep["unmapped_columns"]:
                st.caption("Ignored columns: " + ", ".join(map(str, rep["unmapped_columns"])))

    st.divider()
    st.subheader("Run history")
    store = get_store()
    hist = store.recent_runs(25)
    if hist.empty:
        st.info("No runs recorded yet.")
        return
    view = hist[["started_at", "status", "source", "rows_in", "items", "duration_s", "reused",
                 "health_score", "capital_blocked_dead", "revenue_at_risk", "failed_stage",
                 "run_id"]].copy()
    view["started_at"] = pd.to_datetime(view["started_at"]).dt.strftime("%d-%m-%Y %H:%M:%S")
    view["reused"] = view["reused"].astype(bool)
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "health_score": st.column_config.NumberColumn("health", format="%.1f"),
        "capital_blocked_dead": st.column_config.NumberColumn("dead stock (Rs)", format="%.0f"),
        "revenue_at_risk": st.column_config.NumberColumn("sales at risk (Rs)", format="%.0f"),
        "duration_s": st.column_config.NumberColumn("seconds", format="%.2f"),
    })
    pick = st.selectbox("Inspect an earlier run", hist["run_id"],
                        format_func=lambda rid: f"{rid} · {hist.set_index('run_id').loc[rid, 'status']}")
    if pick:
        stg = store.stages(pick)
        if not stg.empty:
            stg["warnings"] = stg["warnings"].map(len)
            st.dataframe(stg.drop(columns=["id", "run_id"]), hide_index=True,
                         width="stretch")
