"""Purchase plan: the best reorders for the cash the owner actually has."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from core.export import sanitize_frame
from core.formatting import inr
from core.optimizer import PurchasePlan, greedy_full_orders, optimize_purchases
from ui.common import ensure_result, no_results_yet, page_header, section


@st.cache_data(max_entries=20, show_spinner="Finding the best orders for your budget...")
def _plan(fingerprint: str, budget: float, _decided: pd.DataFrame) -> tuple[PurchasePlan, float]:
    """Optimised plan and the greedy baseline's value, cached per run and budget."""
    plan = optimize_purchases(_decided, budget)
    return plan, greedy_full_orders(_decided, budget)[1]


def render() -> None:
    result = ensure_result()
    page_header(
        "Purchase plan",
        "Not enough cash for every reorder? Get the orders that "
        "protect the most profit for the money you have.",
    )
    if no_results_yet(result):
        return
    d: pd.DataFrame = result.outputs["decided"]
    if not d["stock_known"].all():
        st.info(
            "This needs a stock list: without stock counts there are no reorder "
            "quantities to choose between. Upload one on the Data page."
        )
        return
    full_cost = float(d.loc[d["action"] == "Reorder", "cash_needed"].sum())
    if full_cost <= 0:
        st.success("Nothing needs reordering right now.")
        return

    with st.container(border=True):
        section("Your budget", f"All suggested reorders together cost {inr(full_cost)}.")
        default = float(math.ceil(full_cost * 0.5 / 1000) * 1000)
        budget = st.number_input(
            "Cash available for purchases (Rs)",
            min_value=0.0,
            value=min(default, full_cost),
            step=5000.0,
            format="%.0f",
        )
    plan, greedy_value = _plan(result.fingerprint, float(budget), d)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spend", inr(plan.total_cost), border=True, help="Never more than the budget.")
    c2.metric(
        "Profit protected",
        inr(plan.total_value),
        border=True,
        help="Expected gross profit that would otherwise be lost to stock-outs over "
        "each item's lead time + 30 days.",
    )
    c3.metric(
        "Whole orders by risk",
        inr(greedy_value),
        border=True,
        help="Same budget, buying complete suggested orders in order of sales at risk "
        "until the money runs out (what one might do by hand).",
    )
    c4.metric(
        "Of the full plan's profit",
        f"{plan.total_value / plan.full_value:.0%}" if plan.full_value else "-",
        border=True,
        help=f"Buying everything ({inr(plan.full_cost)}) protects {inr(plan.full_value)}.",
    )
    gain = plan.total_value - greedy_value
    if gain > 1:
        st.caption(
            f"Optimizing protects **{inr(gain)} more** profit than buying whole orders "
            "by risk with the same money, mainly by ordering part quantities: the "
            "first units of an order prevent the most lost sales."
        )

    funded = plan.funded
    with st.container(border=True):
        section(
            "Orders to place",
            f"{len(funded)} of {len(plan.lines)} reorders funded · "
            "draft only, nothing is ordered automatically",
        )
        if funded.empty:
            st.info("The budget is too small for any order.")
        else:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Product": funded["product_name"].astype(str),
                        "Supplier": funded["supplier"].astype(str),
                        "Order qty": funded["order_qty"].astype(int),
                        "Suggested qty": funded["suggested_qty"].astype(int),
                        "Cost": [inr(v) for v in funded["cost"]],
                        "Profit protected": [inr(v) for v in funded["value"]],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            po = funded.groupby("supplier", as_index=False).agg(
                items=("sku", "size"), cost=("cost", "sum")
            )
            st.caption(
                "By supplier: "
                + " · ".join(
                    f"{r.supplier} {inr(r.cost)} ({r.items} items)" for r in po.itertuples()
                )
            )
            draft = sanitize_frame(
                funded[["supplier", "sku", "product_name", "order_qty", "cost"]]
                .rename(
                    columns={
                        "supplier": "Supplier",
                        "sku": "Item code",
                        "product_name": "Product",
                        "order_qty": "Order qty",
                        "cost": "Cost (Rs)",
                    }
                )
                .sort_values("Supplier")
            )
            st.download_button(
                "Purchase order draft (CSV)",
                draft.to_csv(index=False).encode("utf-8-sig"),
                file_name="stocksense_purchase_plan.csv",
                mime="text/csv",
                icon=":material/download:",
            )
        unfunded = plan.lines[plan.lines["order_qty"] == 0]
        if len(unfunded):
            with st.expander(f"Not funded at this budget ({len(unfunded)})"):
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Product": unfunded["product_name"].astype(str),
                            "Suggested qty": unfunded["suggested_qty"].astype(int),
                            "Profit it would protect": [inr(v) for v in unfunded["full_value"]],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )

    with st.expander("How the plan is chosen"):
        st.markdown(
            "- Each reorder can be bought at 0, 25, 50, 75 or 100 % of its suggested "
            "quantity.\n"
            "- Value of an order = (expected units short without it − expected units short "
            "with it) × (price − cost), over lead time + 30 days, using the same demand "
            "model as the stock-out risk.\n"
            "- The combination with the most total value whose cost fits the budget is found "
            "exactly (a knapsack solved by dynamic programming); tests confirm it matches "
            "trying every combination on small cases.\n"
            "- Costs are rounded up to a small rupee step, so the plan never exceeds the "
            "budget."
        )
