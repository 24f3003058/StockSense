"""StockSense - Streamlit entry point (thin UI over the ``core`` package).

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from ui import (
    dashboard_view,
    data_view,
    pipeline_view,
    products_view,
    purchase_view,
    settings_view,
)
from ui.common import ASSETS, apply_theme, ensure_result, sidebar_status

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="StockSense · cash-recovery autopilot",
                   page_icon=str(ASSETS / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()
ensure_result()  # the demo shop is ready on first visit, no setup

pages = {
    "dashboard": st.Page(dashboard_view.render, title="Dashboard",
                         icon=":material/space_dashboard:", default=True),
    "products": st.Page(products_view.render, title="Products", icon=":material/inventory_2:",
                        url_path="products"),
    "purchase": st.Page(purchase_view.render, title="Purchase plan",
                        icon=":material/shopping_cart:", url_path="purchase"),
    "data": st.Page(data_view.render, title="Data", icon=":material/upload_file:",
                    url_path="data"),
    "pipeline": st.Page(pipeline_view.render, title="Pipeline", icon=":material/account_tree:",
                        url_path="pipeline"),
    "assumptions": st.Page(settings_view.render, title="Assumptions", icon=":material/tune:",
                           url_path="assumptions"),
}
nav = st.navigation(list(pages.values()), position="top")
sidebar_status(pages["data"])
nav.run()
