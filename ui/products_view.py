"""Products: filterable table of every item and a detail view explaining its decision."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.actions import ACTIONS, IMPACT_LABELS
from core.classification import HEALTH_ORDER
from core.formatting import inr
from ui.charts import history_forecast
from ui.common import chart, ensure_result, no_results_yet, page_header, section


def _filters(d: pd.DataFrame) -> pd.DataFrame:
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 0.8, 1.2, 1.4])
    health = c1.multiselect("Health", HEALTH_ORDER, placeholder="All")
    action = c2.multiselect("Action", list(ACTIONS), placeholder="All")
    abc = c3.multiselect("ABC", ["A", "B", "C"], placeholder="All")
    cats = sorted(d["category"].astype(str).unique())
    category = c4.multiselect("Category", cats, placeholder="All")
    query = c5.text_input("Search name or code", placeholder="e.g. socks")
    m = pd.Series(True, index=d.index)
    if health:
        m &= d["health"].astype(str).isin(health)
    if action:
        m &= d["action"].isin(action)
    if abc:
        m &= d["abc"].isin(abc)
    if category:
        m &= d["category"].astype(str).isin(category)
    if query:
        q = query.strip().lower()
        m &= d["product_name"].astype(str).str.lower().str.contains(q, regex=False) | d[
            "sku"
        ].astype(str).str.lower().str.contains(q, regex=False)
    return d[m]


def _table(view: pd.DataFrame) -> None:
    t = pd.DataFrame(
        {
            "Code": view["sku"].astype(str),
            "Product": view["product_name"].astype(str),
            "Category": view["category"].astype(str),
            "Health": view["health"].astype(str),
            "ABC": view["abc"],
            "XYZ": view["xyz"],
            "Action": view["action_label"],
            "Money (Rs)": view["impact_value"].round(0),
            "Money means": view["impact_type"].map(IMPACT_LABELS).fillna("-"),
            "Stock": view["stock_on_hand"],
            "Forecast/day": view["forecast_daily"].round(2),
            "Stock-out risk": view["stockout_prob"],
            "Days since sale": view["days_since_last_sale"],
            "Stock at cost (Rs)": view["stock_value_cost"].round(0),
            "Recent sales (Rs)": view["revenue_window"].round(0),
        }
    ).sort_values(["Money (Rs)", "Recent sales (Rs)"], ascending=False)
    if not view["stock_known"].all():
        # No stock count: drop columns that would only show blanks or zeros.
        t = t.drop(
            columns=["Money (Rs)", "Money means", "Stock", "Stock-out risk", "Stock at cost (Rs)"]
        )
        t.insert(7, "Keep at least", np.ceil(view.loc[t.index, "reorder_point"]))
    st.dataframe(
        t,
        hide_index=True,
        width="stretch",
        height=380,
        column_config={
            "Money (Rs)": st.column_config.NumberColumn(format="%d"),
            "Stock-out risk": st.column_config.ProgressColumn(
                min_value=0, max_value=1, format="percent"
            ),
            "Stock at cost (Rs)": st.column_config.NumberColumn(format="%d"),
            "Recent sales (Rs)": st.column_config.NumberColumn(
                format="%d", help="Sales value in the last 90 days."
            ),
            "Days since sale": st.column_config.NumberColumn(format="%d"),
            "Keep at least": st.column_config.NumberColumn(
                format="%d", help="Reorder point in units: count your stock against this."
            ),
        },
    )


def _detail(row: pd.Series, result) -> None:
    st.markdown(f"#### {row['product_name']}  ·  `{row['sku']}`")
    st.caption(
        f"{row['category']} · supplier {row['supplier']} · price {inr(row['unit_price'])}"
        f" · cost {inr(row['unit_cost'])}"
        + (" (estimated)" if bool(row.get("cost_estimated")) else "")
        + f" · lead time {row['lead_time_days']:.0f} days"
    )

    st.success(
        f"**Recommended: {row['action_label']}** — {row['reason']}"
        + (f"\n\n{row['impact_text']}" if row.get("impact_text") else "")
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Health", str(row["health"]), border=True)
    k2.metric(
        "Class",
        f"{row['abc']}{row['xyz']}",
        border=True,
        help="ABC = revenue share, XYZ = how steady sales are.",
    )
    if bool(row.get("stock_known", True)):
        k3.metric("In stock", f"{row['stock_on_hand']:,.0f}", border=True)
        dts = row["days_until_stockout"]
        k4.metric(
            "Lasts about", "no demand" if not np.isfinite(dts) else f"{dts:,.0f} days", border=True
        )
        p = float(row["stockout_prob"])
        short = "Under 1%" if p < 0.005 else "Over 99%" if 0.995 <= p < 1 else f"{p:.0%}"
        k5.metric("Stock-out risk", short, help=row["risk_text"], border=True)
    else:
        unknown = "Needs a stock list to calculate."
        k3.metric("In stock", "Unknown", help=unknown, border=True)
        k4.metric(
            "Keep at least",
            f"{np.ceil(row['reorder_point']):,.0f} units",
            help="Reorder point: demand over the lead time plus safety stock.",
            border=True,
        )
        k5.metric("Stock-out risk", "Unknown", help=unknown, border=True)

    weekly = result.outputs["weekly"]
    hist = weekly.loc[row["sku"]] if row["sku"] in weekly.index else pd.Series(dtype=float)
    fc = result.outputs["forecasts"]
    fc = fc[fc["sku"] == row["sku"]]
    weeks = pd.DataFrame(
        {"Week ending": pd.to_datetime(hist.index).strftime("%d %b %Y"), "Units sold": hist.values}
    )
    if len(fc):
        weeks = pd.concat(
            [
                weeks,
                pd.DataFrame(
                    {
                        "Week ending": pd.to_datetime(fc["week_end"]).dt.strftime("%d %b %Y"),
                        "Forecast": fc["forecast"].round(1).to_numpy(),
                        "80% range": [
                            f"{lo:.0f} to {hi:.0f}" for lo, hi in zip(fc["lo"], fc["hi"])
                        ],
                    }
                ),
            ],
            ignore_index=True,
        )
    chart(
        history_forecast(hist, fc),
        weeks,
        "Line chart of units sold per week, followed by the weekly forecast and its 80% range.",
    )
    lo, hi = row.get("forecast_total_lo"), row.get("forecast_total_hi")
    st.caption(
        f"Forecast model: {row.get('model_name', '-')}. {row.get('forecast_reason', '')} "
        f"Next {len(fc)} weeks: about {row.get('forecast_total', 0):,.0f} units "
        f"(80% range {lo:,.0f} to {hi:,.0f})."
        if pd.notna(lo)
        else ""
    )
    if pd.notna(row.get("holdout_wape")):
        st.caption(
            f"On the 8 held-back weeks this model's error was {row['holdout_wape']:.0%} "
            f"vs {row['holdout_wape_naive']:.0%} for the naive average."
        )

    with st.expander("Why these classes and numbers"):
        st.markdown(
            f"- **Health {row['health']}:** {row['health_reason']}\n"
            f"- **ABC {row['abc']}:** {row['abc_reason']}\n"
            f"- **XYZ {row['xyz']}:** {row['xyz_reason']}\n"
            f"- **Season:** {row.get('season_reason') or 'Not seasonal.'}\n"
            f"- **Reorder maths:** safety stock = z {row['z']:.2f} x daily variation "
            f"{row['forecast_daily_std']:.2f} x sqrt({row['lead_time_days']:.0f}) = "
            f"{row['safety_stock']:.1f}; reorder point = {row['forecast_daily']:.2f}/day x "
            f"{row['lead_time_days']:.0f} days + {row['safety_stock']:.1f} = "
            f"{row['reorder_point']:.1f}.\n"
            f"- **Risk:** {row['risk_text']}."
        )


def render() -> None:
    result = ensure_result()
    page_header(
        "Products",
        "Every product with its class, risk and recommended action. Filter, "
        "then open one to see the reasoning.",
    )
    if no_results_yet(result):
        return
    d: pd.DataFrame = result.outputs["decided"]
    with st.container(border=True):
        view = _filters(d)
        stock_txt = (
            f"stock at cost {inr(view['stock_value_cost'].sum())}"
            if d["stock_known"].all()
            else "stock not provided"
        )
        order_txt = (
            "sorted by money involved, then recent sales"
            if d["stock_known"].all()
            else "sorted by recent sales"
        )
        st.caption(f"{len(view)} of {len(d)} products · {stock_txt} · {order_txt}")
        if view.empty:
            st.info("No products match these filters.")
            return
        _table(view)

    with st.container(border=True):
        section("Product detail", "Pick a product (list follows your filters)")
        ordered = view.sort_values(["impact_value", "revenue_window"], ascending=False)
        labels = {
            r.sku: f"{r.product_name} ({r.sku}) — {r.action_label}" for r in ordered.itertuples()
        }
        sku = st.selectbox(
            "Open a product", list(labels), format_func=labels.get, label_visibility="collapsed"
        )
        if sku:
            _detail(d[d["sku"] == sku].iloc[0], result)
