"""StockSense - Streamlit entry point (thin UI over the ``core`` package).

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from core.ingest import IngestError
from core.pipeline import InputFile, clear_cache, load_demo_inputs
from ui import dashboard_view, data_view, pipeline_view, products_view, settings_view
from ui.common import apply_theme, run_and_remember

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="StockSense", page_icon="📦", layout="wide")
apply_theme()


def sidebar() -> None:
    with st.sidebar:
        st.markdown('<p class="ss-brand">StockSense</p>'
                    '<p class="ss-tag">Cash-recovery autopilot for small retailers</p>',
                    unsafe_allow_html=True)
        st.markdown("**Your data**")
        source = st.radio("Data source", ["Demo shop (synthetic)", "Upload my files"],
                          label_visibility="collapsed")
        if source.startswith("Demo"):
            if st.button("Load demo data", type="primary", width="stretch"):
                sales, stock = load_demo_inputs()
                run_and_remember(sales, stock, demo=True)
            return
        sales_up = st.file_uploader("Sales export (CSV, TSV or XLSX)",
                                    type=["csv", "tsv", "txt", "xlsx"], key="sales_up")
        stock_up = st.file_uploader("Current stock list (optional)",
                                    type=["csv", "tsv", "txt", "xlsx"], key="stock_up")
        st.caption("Needs at least: date, item code or name, quantity sold. "
                   "Files stay in this session; nothing is sent anywhere.")
        if st.button("Run pipeline", type="primary", width="stretch", disabled=sales_up is None):
            try:
                sales = InputFile(sales_up.name, sales_up.getvalue())
                stock = InputFile(stock_up.name, stock_up.getvalue()) if stock_up else None
                result = run_and_remember(sales, stock, demo=False)
                if result.ok:
                    st.success("Done. See each screen for results.")
                else:
                    st.error(f"Stopped at '{result.failed_stage}'. Details on the Pipeline screen.")
            except IngestError as e:
                st.error(str(e))
        if st.button("Clear cached results", width="stretch"):
            clear_cache()


sidebar()
nav = st.navigation([
    st.Page(dashboard_view.render, title="Dashboard", icon="💰", default=True),
    st.Page(products_view.render, title="Products", icon="📦", url_path="products"),
    st.Page(pipeline_view.render, title="Pipeline", icon="⚙️", url_path="pipeline"),
    st.Page(data_view.render, title="Data", icon="🧹", url_path="data"),
    st.Page(settings_view.render, title="Assumptions", icon="🎚️", url_path="assumptions"),
])
nav.run()
