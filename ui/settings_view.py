"""Assumptions screen: every assumption in one place, the key ones editable."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from core.reorder import explain_formula
from ui.common import current_config, ensure_result, page_header, rerun_current, section


def render() -> None:
    ensure_result()
    cfg = current_config()
    page_header(
        "Assumptions",
        "Every number comes from your data plus these assumptions. "
        "Change one and the whole analysis runs again.",
    )

    with st.form("settings"):
        c1, c2, c3 = st.columns(3)
        with c1:
            section("Stock policy")
            service = st.slider(
                "Service level (chance of not running out)",
                0.80,
                0.99,
                cfg.reorder.service_level,
                0.01,
            )
            lead = st.number_input(
                "Default supplier lead time (days)",
                1,
                90,
                cfg.assumptions.default_lead_time_days,
                help="Used only when your file has no lead time for an item.",
            )
            cover = st.number_input(
                "Order enough for lead time + (days)", 7, 120, cfg.reorder.target_cover_days
            )
        with c2:
            section("Health thresholds")
            dead = st.number_input(
                "Dead after no sale for (days)", 30, 365, cfg.classification.dead_after_days
            )
            slow = st.number_input(
                "Slow after no sale for (days)", 14, 180, cfg.classification.slow_after_days
            )
            slow_cover = st.number_input(
                "Slow when stock lasts more than (days)",
                30,
                720,
                int(cfg.classification.slow_cover_days),
            )
        with c3:
            section("Clearance assumptions")
            elasticity = st.slider(
                "Price elasticity",
                0.5,
                4.0,
                cfg.actions.price_elasticity,
                0.1,
                help="2.0 means 20% off sells about 1.56x faster.",
            )
            liq = st.slider(
                "Bulk liquidation recovers (share of cost)",
                0.2,
                1.0,
                cfg.actions.liquidation_recovery,
                0.05,
            )
            horizon = st.slider("Forecast horizon (weeks)", 4, 12, cfg.forecast.horizon_weeks)
        b1, b2, _ = st.columns([1, 1, 3])
        apply = b1.form_submit_button("Apply and run again", type="primary", width="stretch")
        reset = b2.form_submit_button("Reset to defaults", width="stretch")

    if apply:
        if slow >= dead:
            st.error("'Slow after' must be fewer days than 'Dead after'.")
        else:
            st.session_state["config"] = replace(
                cfg,
                reorder=replace(
                    cfg.reorder, service_level=float(service), target_cover_days=int(cover)
                ),
                assumptions=replace(cfg.assumptions, default_lead_time_days=int(lead)),
                classification=replace(
                    cfg.classification,
                    dead_after_days=int(dead),
                    slow_after_days=int(slow),
                    slow_cover_days=float(slow_cover),
                ),
                actions=replace(
                    cfg.actions, price_elasticity=float(elasticity), liquidation_recovery=float(liq)
                ),
                forecast=replace(cfg.forecast, horizon_weeks=int(horizon)),
            )
            r = rerun_current()
            if r.ok:
                st.success("Updated: every screen now uses these settings.")
            else:
                st.error(r.error)
            cfg = current_config()
    if reset:
        st.session_state.pop("config", None)
        rerun_current()
        st.success("Back to the default settings.")
        cfg = current_config()

    left, right = st.columns(2)
    with left, st.container(border=True):
        section("How the reorder numbers are computed")
        st.markdown(explain_formula(cfg.reorder.service_level))
    with right, st.container(border=True):
        section("Known limitations")
        st.markdown(
            "- One year of data cannot prove a season repeats.\n"
            "- Festival dates are approximate.\n"
            "- Price elasticity and liquidation recovery are assumptions, not measured.\n"
            "- Costs missing from your file are estimated and flagged per product."
        )
    with st.expander("Every setting in use (technical)"):
        rows = [
            (group, k.replace("_", " "), str(v))
            for group, values in asdict(cfg).items()
            for k, v in values.items()
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Group", "Setting", "Value"]),
            hide_index=True,
            width="stretch",
            height=360,
        )
