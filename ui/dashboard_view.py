"""Money dashboard: headline rupee figures, where the money is stuck, and what to do first."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.actions import ACTIONS, IMPACT_LABELS, PRIORITY_IMPACTS
from core.classification import HEALTH_ORDER
from core.formatting import inr
from ui.charts import abc_xyz_heatmap, hbar_money
from ui.common import (
    current_config,
    ensure_result,
    export_files,
    no_results_yet,
    synthetic_banner,
)

ACTION_FIGURE = {
    "Reorder": "sales at risk without the order", "Hold": "saved by not marking down",
    "Discount": "expected cash back", "Bundle": "capital tied up",
    "Liquidate": "expected cash back", "Stop buying": "purchase avoided",
}

ACTION_HELP = {
    "Reorder": "Stock will run short before the next delivery.",
    "Hold": "Nothing to do now (or keep for next season).",
    "Discount": "Mark down to turn slow/dead stock into cash.",
    "Bundle": "Pair with a fast seller to move it without a shop-wide discount.",
    "Liquidate": "Sell the lot in bulk/clearance and stop reordering.",
    "Stop buying": "Demand has gone; do not reorder.",
}


def render() -> None:
    result = ensure_result()
    st.subheader("Money dashboard")
    synthetic_banner()
    if no_results_yet(result):
        return
    d: pd.DataFrame = result.outputs["decided"]
    rep = result.report
    st.caption(f"Data up to {rep['as_of']} · {rep['items']} products · stock at cost "
               f"{inr(rep['stock_value_cost'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cash stuck in dead stock", inr(rep["capital_blocked_dead"]),
              help="Stock at cost of items with no sale for 90+ days (or never sold).")
    c2.metric("Sales at risk from stock-outs", inr(rep["revenue_at_risk"]),
              help="Expected demand you cannot serve in the next lead time + 30 days unless "
                   "you reorder (forecast-based).")
    c3.metric("Cash you can recover", inr(rep["recoverable_cash"]),
              help="Expected cash from the recommended discounts and liquidations "
                   "(uses the stated elasticity and liquidation assumptions).")
    c4.metric("Inventory health", f"{rep['health_score']:.0f} / 100",
              help="60% share of stock value that is moving + 40% share of revenue from items "
                   "with under 50% stock-out risk.")
    st.caption(f"Reorders recommended need {inr(rep['cash_for_reorders'])} of cash. "
               f"{rep['items_at_risk']} items have a 50%+ chance of running out before the "
               "next delivery.")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Where your stock money sits** (stock at cost, by health)")
        bh = rep["by_health"]
        st.plotly_chart(hbar_money(
            HEALTH_ORDER, [bh[h]["stock_value_cost"] for h in HEALTH_ORDER],
            [f"{bh[h]['items']} items" for h in HEALTH_ORDER]),
            width="stretch", config={"displayModeBar": False})
        st.markdown("**Products by revenue (ABC) and predictability (XYZ)**")
        counts = pd.crosstab(d["abc"], d["xyz"]).reindex(index=list("ABC"), columns=list("XYZ"),
                                                         fill_value=0)
        values = d.pivot_table(index="abc", columns="xyz", values="stock_value_cost",
                               aggfunc="sum").reindex(index=list("ABC"), columns=list("XYZ")) \
            .fillna(0)
        st.plotly_chart(abc_xyz_heatmap(counts, values), width="stretch",
                        config={"displayModeBar": False})
        st.caption("AX items sell a lot and steadily: never let them run out. CZ items earn "
                   "little and are erratic: keep stock thin.")
    with right:
        st.markdown("**Action plan**")
        ba = rep["by_action"]
        plan = pd.DataFrame({
            "Action": list(ACTIONS),
            "Items": [ba[a]["items"] for a in ACTIONS],
            "Money involved": [inr(ba[a]["impact_value"]) if ba[a]["impact_value"] else "-"
                               for a in ACTIONS],
            "What that figure is": [ACTION_FIGURE[a] for a in ACTIONS],
            "Cash needed": [inr(ba[a]["cash_needed"]) if ba[a]["cash_needed"] else "-"
                            for a in ACTIONS],
        })
        st.dataframe(plan, hide_index=True, width="stretch", column_config={
            "Action": st.column_config.TextColumn(
                help="; ".join(f"{a}: {h}" for a, h in ACTION_HELP.items()))})
        st.markdown("**Do these first** (most sales protected or cash recovered)")
        top = d[d["impact_type"].isin(PRIORITY_IMPACTS)]             .sort_values("impact_value", ascending=False).head(8)
        st.dataframe(pd.DataFrame({
            "Product": top["product_name"].astype(str),
            "Action": top["action_label"],
            "Money": [f"{inr(v)} {IMPACT_LABELS[t].lower()}"
                      for v, t in zip(top["impact_value"], top["impact_type"])],
            "Why": top["reason"],
        }), hide_index=True, width="stretch",
            column_config={"Why": st.column_config.TextColumn(width="large")})

    st.markdown("**Forecast accuracy (measured, not claimed)**")
    st.info(rep.get("forecast_text") or "Not measured.")
    m = rep.get("forecast", {})
    if m.get("models_used"):
        st.caption("Models chosen per product: " + ", ".join(
            f"{k} {v}" for k, v in sorted(m["models_used"].items(), key=lambda kv: -kv[1])))

    st.divider()
    demo = st.session_state.get("is_demo", True)
    xlsx, csv = export_files(result.fingerprint, demo, result, current_config())
    e1, e2, _ = st.columns([1, 1, 2])
    e1.download_button("Download action plan (Excel)", xlsx,
                       file_name=f"stocksense_action_plan_{rep['as_of']}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch")
    e2.download_button("Download action plan (CSV)", csv,
                       file_name=f"stocksense_action_plan_{rep['as_of']}.csv", mime="text/csv",
                       width="stretch")
    st.caption("Exports are drafts for you to review. Nothing is ever sent automatically.")
