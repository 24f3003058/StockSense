"""Money dashboard: headline rupee figures, where the money is stuck, and what to do first."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.actions import ACTIONS, IMPACT_LABELS, PRIORITY_IMPACTS
from core.classification import HEALTH_ORDER
from core.formatting import inr
from ui.charts import abc_xyz_heatmap, hbar_money
from ui.common import (
    chart,
    current_config,
    ensure_result,
    export_files,
    money,
    no_results_yet,
    page_header,
    section,
)

ACTION_ICON = {
    "Reorder": "🛒",
    "Hold": "⏸️",
    "Discount": "🏷️",
    "Bundle": "🎁",
    "Liquidate": "💸",
    "Stop buying": "⛔",
    "Check stock": "🔎",
}
ACTION_FIGURE = {
    "Reorder": "sales at risk without the order",
    "Hold": "saved by not marking down",
    "Discount": "expected cash back",
    "Bundle": "capital tied up",
    "Liquidate": "expected cash back",
    "Stop buying": "purchase avoided",
    "Check stock": "needs a stock count",
}
ACTION_HELP = {
    "Reorder": "Stock will run short before the next delivery.",
    "Hold": "Nothing to do now (or keep for next season).",
    "Discount": "Mark down to turn slow or dead stock into cash.",
    "Bundle": "Pair with a fast seller to move it without a shop-wide discount.",
    "Liquidate": "Sell the lot in bulk or at clearance and stop reordering.",
    "Stop buying": "Demand has gone; do not reorder.",
    "Check stock": "Stock level unknown: count it and compare with the 'keep at least' level.",
}


def _no_stock_kpis(d: pd.DataFrame, rep: dict) -> None:
    st.warning(
        "**No stock list was uploaded, so stock levels are unknown.** Reorder "
        "quantities, stock-out risk, dead-stock value and recoverable cash need a stock "
        "count and are not shown. Upload a stock list on the Data page for the full "
        "picture. Everything below comes from sales alone.",
        icon=":material/inventory:",
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sales in the last 90 days", inr(d["revenue_window"].sum()), border=True)
    c2.metric(
        "Products selling now",
        f"{int((d['avg_daily_demand'] > 0).sum()):,}",
        help="Products with at least one sale in the last 90 days.",
        border=True,
    )
    c3.metric(
        "Stop buying",
        f"{rep['by_action']['Stop buying']['items']:,} products",
        help="No sale in 90+ days, or sales fell by half or more.",
        border=True,
    )
    c4.metric(
        "Count these first",
        f"{rep['by_action']['Check stock']['items']:,} products",
        help="Selling products whose stock you should check against the 'keep at least' level.",
        border=True,
    )


def _kpis(rep: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Cash stuck in dead stock",
        inr(rep["capital_blocked_dead"]),
        border=True,
        help="Stock at cost of items with no sale for 90+ days (or never sold).",
    )
    c2.metric(
        "Sales at risk from stock-outs",
        inr(rep["revenue_at_risk"]),
        border=True,
        help="Forecast demand you cannot serve in the next lead time + 30 days unless you reorder.",
    )
    c3.metric(
        "Cash you can recover",
        inr(rep["recoverable_cash"]),
        border=True,
        help="Expected cash from the recommended discounts and liquidations (uses the "
        "stated elasticity and liquidation assumptions).",
    )
    c4.metric(
        "Inventory health",
        f"{rep['health_score']:.0f} / 100",
        border=True,
        help="60% share of stock value that is moving + 40% share of revenue from items "
        "with under 50% stock-out risk.",
    )
    st.caption(
        f"Recommended reorders need **{inr(rep['cash_for_reorders'])}** of cash · "
        f"**{rep['items_at_risk']}** items have a 50%+ chance of running out before the "
        f"next delivery · total stock at cost {inr(rep['stock_value_cost'])}."
    )


def _money_where(rep: dict, d: pd.DataFrame) -> None:
    if not rep.get("stock_known", True):
        with st.container(border=True):
            section(
                "Where your sales come from",
                "Sales value in the last 90 days, by how fast products sell",
            )
            health = d["health"].astype(str)
            sales = [float(d.loc[health == h, "revenue_window"].sum()) for h in HEALTH_ORDER]
            items = [int((health == h).sum()) for h in HEALTH_ORDER]
            chart(
                hbar_money(HEALTH_ORDER, sales, [f"{n} items" for n in items], height=232),
                pd.DataFrame(
                    {
                        "Health": HEALTH_ORDER,
                        "Products": items,
                        "Sales, 90 days": [inr(v) for v in sales],
                    }
                ),
                "Bar chart of sales value in the last 90 days for Fast, Medium, Slow and Dead "
                "products.",
            )
            st.caption("Dead = no sale in 90+ days · Slow = no sale in 45+ days.")
        return
    with st.container(border=True):
        section("Where your stock money sits", "Stock at cost, by how fast it sells")
        bh = rep["by_health"]
        chart(
            hbar_money(
                HEALTH_ORDER,
                [bh[h]["stock_value_cost"] for h in HEALTH_ORDER],
                [f"{bh[h]['items']} items" for h in HEALTH_ORDER],
                height=232,
            ),
            pd.DataFrame(
                {
                    "Health": HEALTH_ORDER,
                    "Products": [bh[h]["items"] for h in HEALTH_ORDER],
                    "Stock at cost": [inr(bh[h]["stock_value_cost"]) for h in HEALTH_ORDER],
                }
            ),
            "Bar chart of stock value at cost held in Fast, Medium, Slow and Dead products.",
        )
        st.caption("Dead = no sale in 90+ days · Slow = no sale in 45+ days or 4+ months of stock.")


def _action_plan(rep: dict) -> None:
    with st.container(border=True):
        section("Action plan", "One action per product, each with a reason")
        ba = rep["by_action"]
        shown = [a for a in ACTIONS if a != "Check stock" or ba[a]["items"]]
        plan = pd.DataFrame(
            {
                "Action": [f"{ACTION_ICON[a]} {a}" for a in shown],
                "Items": [ba[a]["items"] for a in shown],
                "Money involved": [money(ba[a]["impact_value"]) for a in shown],
                "What the figure is": [ACTION_FIGURE[a] for a in shown],
            }
        )
        st.dataframe(
            plan,
            hide_index=True,
            width="stretch",
            column_config={
                "Action": st.column_config.TextColumn(
                    help=" · ".join(f"{a}: {h}" for a, h in ACTION_HELP.items())
                ),
                "Items": st.column_config.NumberColumn(width="small"),
            },
        )


def _count_first(d: pd.DataFrame) -> None:
    with st.container(border=True):
        section(
            "Count these first",
            "Your best sellers, by sales in the last 90 days. Check "
            "each one's stock against the 'keep at least' level.",
        )
        top = (
            d[d["action"] == "Check stock"].sort_values("revenue_window", ascending=False).head(10)
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Product": top["product_name"].astype(str),
                    "Sales, 90 days": [inr(v) for v in top["revenue_window"]],
                    "Keep at least": [f"{v:,.0f} units" for v in np.ceil(top["reorder_point"])],
                    "If fewer, order up to": [
                        f"{v:,.0f} units" for v in np.ceil(top["order_up_to"])
                    ],
                    "Class": top["abc"] + top["xyz"],
                }
            ),
            hide_index=True,
            width="stretch",
        )


def _do_first(d: pd.DataFrame) -> None:
    with st.container(border=True):
        section(
            "Do these first",
            "Ranked by sales protected or cash recovered. The Products "
            "page shows the full reasoning for each.",
        )
        top = (
            d[d["impact_type"].isin(PRIORITY_IMPACTS)]
            .sort_values("impact_value", ascending=False)
            .head(8)
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Product": top["product_name"].astype(str),
                    "Action": [
                        f"{ACTION_ICON.get(a, '')} {lab}"
                        for a, lab in zip(top["action"], top["action_label"])
                    ],
                    "Money": [inr(v) for v in top["impact_value"]],
                    "Meaning": [IMPACT_LABELS[t] for t in top["impact_type"]],
                    "Why": top["reason"],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Product": st.column_config.TextColumn(width="medium"),
                "Action": st.column_config.TextColumn(width="small"),
                "Money": st.column_config.TextColumn(width="small"),
                "Meaning": st.column_config.TextColumn(width="small"),
                "Why": st.column_config.TextColumn(width="large"),
            },
        )


def _analysis(d: pd.DataFrame, rep: dict) -> None:
    left, right = st.columns(2)
    with left, st.container(border=True):
        section(
            "Products by revenue and predictability",
            "ABC = share of revenue (A = top 80%) · XYZ = how steady weekly sales are",
        )
        counts = pd.crosstab(d["abc"], d["xyz"]).reindex(
            index=list("ABC"), columns=list("XYZ"), fill_value=0
        )
        values = (
            d.pivot_table(index="abc", columns="xyz", values="stock_value_cost", aggfunc="sum")
            .reindex(index=list("ABC"), columns=list("XYZ"))
            .fillna(0)
        )
        grid = [
            {
                "Class": f"{a}{x}",
                "Products": int(counts.loc[a, x]),
                "Stock at cost": inr(values.loc[a, x]),
            }
            for a in counts.index
            for x in counts.columns
        ]
        chart(
            abc_xyz_heatmap(counts, values),
            pd.DataFrame(grid),
            "3 by 3 grid counting products in each revenue class (A, B, C) and "
            "predictability class (X, Y, Z); darker cells hold more products.",
        )
        st.caption(
            "AX items sell a lot and steadily: never let them run out. CZ items earn little "
            "and are erratic: keep stock thin."
        )
    with right, st.container(border=True):
        section("Forecast accuracy", "Measured on the last 8 weeks, which the models never saw")
        m = rep.get("forecast", {})
        if m.get("items_evaluated"):
            a, b = st.columns(2)
            a.metric(
                "Chosen models' error",
                f"{m['wape_model']:.1%}",
                help="WAPE: total absolute error / total units sold, on held-back weeks.",
            )
            b.metric(
                "Simple baseline's error",
                f"{m['wape_naive']:.1%}",
                help="Average of the last 4 weeks, used as the yardstick.",
            )
            a.metric(
                "Weeks inside the 80% range",
                f"{m['interval_coverage']:.0%}",
                help="Share of held-back weeks whose actual sales fell in the forecast range.",
            )
            b.metric("Products measured", f"{m['items_evaluated']}")
            if m["wape_model"] < m["wape_naive"]:
                st.success("The chosen models beat the simple baseline (lower error).")
            else:
                st.warning(
                    "The models did not beat the simple baseline; treat forecasts with caution."
                )
            if m.get("models_used"):
                st.caption(
                    "Models chosen: "
                    + ", ".join(
                        f"{k} ({v})"
                        for k, v in sorted(m["models_used"].items(), key=lambda kv: -kv[1])
                    )
                )
        else:
            st.info(rep.get("forecast_text") or "Not enough history to measure accuracy.")


def _downloads(result, rep: dict) -> None:
    demo = st.session_state.get("is_demo", True)
    xlsx, csv = export_files(result.fingerprint, demo, result, current_config())
    with st.container(border=True):
        section(
            "Take the plan with you",
            "Drafts for you to review. Nothing is ever ordered or sent automatically.",
        )
        e1, e2, _ = st.columns([1, 1, 2])
        e1.download_button(
            "Action plan (Excel)",
            xlsx,
            icon=":material/download:",
            file_name=f"stocksense_action_plan_{rep['as_of']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            type="primary",
        )
        e2.download_button(
            "Action plan (CSV)",
            csv,
            icon=":material/download:",
            file_name=f"stocksense_action_plan_{rep['as_of']}.csv",
            mime="text/csv",
            width="stretch",
        )


def render() -> None:
    result = ensure_result()
    page_header(
        "Money dashboard",
        "Where your cash is stuck, what is about to run out, and what to do about it.",
    )
    if no_results_yet(result):
        return
    d: pd.DataFrame = result.outputs["decided"]
    rep = result.report

    known = rep.get("stock_known", True)
    _kpis(rep) if known else _no_stock_kpis(d, rep)
    left, right = st.columns([1, 1.05])
    with left:
        _money_where(rep, d)
    with right:
        _action_plan(rep)
    _do_first(d) if known else _count_first(d)
    _analysis(d, rep)
    _downloads(result, rep)
