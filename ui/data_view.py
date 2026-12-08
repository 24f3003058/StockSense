"""Data screen: what cleaning changed, and a column-mapping fixer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.cleaning import SALES_REQUIRED, STOCK_REQUIRED, map_columns
from core.ingest import IngestError
from core.pipeline import InputFile, clear_cache, load_demo_inputs
from ui.common import (
    current_config,
    ensure_result,
    page_header,
    rerun_current,
    run_and_remember,
    section,
)

TABLE_TYPES = ["csv", "tsv", "txt", "xlsx"]

FIELD_LABELS = {
    "date": "Sale date",
    "sku": "Item code",
    "product_name": "Product name",
    "category": "Category",
    "qty": "Quantity sold",
    "unit_price": "Selling price",
    "unit_cost": "Cost price",
    "amount": "Line amount",
    "supplier": "Supplier",
    "stock_on_hand": "Current stock",
    "lead_time_days": "Lead time (days)",
}
SALES_FIELDS = [
    "date",
    "sku",
    "product_name",
    "qty",
    "unit_price",
    "unit_cost",
    "amount",
    "category",
    "supplier",
    "stock_on_hand",
]
STOCK_FIELDS = [
    "sku",
    "product_name",
    "stock_on_hand",
    "unit_price",
    "unit_cost",
    "category",
    "supplier",
    "lead_time_days",
]
NONE = "(not in file)"
ISSUE_LABELS = {
    "duplicate_rows_removed": "Duplicate rows removed",
    "missing_date": "Rows without a date",
    "unreadable_date": "Rows with an unreadable date",
    "missing_item": "Rows without an item",
    "missing_qty": "Rows without a quantity",
    "returns_excluded": "Returns (negative qty) excluded",
    "zero_qty_rows": "Zero-quantity rows",
    "future_dates": "Future-dated rows",
    "prices_filled": "Missing prices filled",
    "large_qty_flagged": "Unusually large quantities",
    "missing_stock": "Blank stock counts (taken as 0)",
    "negative_stock": "Negative stock (set 0)",
    "duplicate_items": "Item listed twice in stock",
}


def _issues(rep: dict, title: str) -> None:
    with st.container(border=True):
        section(title, f"{rep['rows_in']:,} rows read · {rep['rows_out']:,} kept")
        if rep["issues"]:
            st.dataframe(
                pd.DataFrame(
                    {
                        "What we found and fixed": [ISSUE_LABELS.get(k, k) for k in rep["issues"]],
                        "Rows": list(rep["issues"].values()),
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.success("No problems found.")


def _upload() -> None:
    with st.container(border=True):
        section(
            "1 · Load your files",
            "A sales export is enough: date, item code or name, and "
            "quantity sold. A current stock list is optional.",
        )
        c1, c2 = st.columns(2)
        sales_up = c1.file_uploader(
            "Sales export (CSV, TSV or Excel)", type=TABLE_TYPES, key="sales_up"
        )
        stock_up = c2.file_uploader(
            "Current stock list (optional)", type=TABLE_TYPES, key="stock_up"
        )
        b1, b2, b3, _ = st.columns([1.1, 1.1, 1, 1.4])
        run = b1.button(
            "Analyse my files",
            type="primary",
            width="stretch",
            disabled=sales_up is None,
            icon=":material/play_arrow:",
        )
        demo = b2.button("Use the demo shop", width="stretch", icon=":material/storefront:")
        if b3.button("Clear cache", width="stretch", help="Forget cached results and recompute."):
            clear_cache()
            st.toast("Cache cleared.")
        if run:
            try:
                sales = InputFile(sales_up.name, sales_up.getvalue())
                stock = InputFile(stock_up.name, stock_up.getvalue()) if stock_up else None
                result = run_and_remember(sales, stock, demo=False)
                if result.ok:
                    st.success("Done. Every page now shows your data.")
                else:
                    st.error(
                        f"Stopped at '{result.failed_stage}'. See the Pipeline page, or fix "
                        "the columns below."
                    )
            except IngestError as e:
                st.error(str(e))
        if demo:
            sales, stock = load_demo_inputs()
            run_and_remember(sales, stock, demo=True)
            st.success("Showing the synthetic demo shop.")
        st.caption("Files stay in this browser session. Nothing is sent anywhere.")


def _mapping_editor(
    kind: str, headers: list[str], fields: list[str], required: tuple[str, ...]
) -> list[tuple[str, str]]:
    current = (st.session_state.get("overrides") or {}).get(kind)
    auto = map_columns(headers, current_config().cleaning.fuzzy_cutoff, current).field_to_header()
    chosen: list[tuple[str, str]] = []  # (column, field); a list so double picks are visible
    cols = st.columns(3)
    for i, f in enumerate(fields):
        options = [NONE] + headers
        default = auto.get(f, NONE)
        label = FIELD_LABELS[f] + (" *" if f in required else "")
        pick = cols[i % 3].selectbox(
            label, options, index=options.index(default), key=f"map_{kind}_{f}"
        )
        if pick != NONE:
            chosen.append((pick, f))
    return chosen


def render() -> None:
    ensure_result()
    page_header("Data", "Load your files, see what cleaning changed, and fix column matching.")
    _upload()
    result = st.session_state["result"]

    reports = result.outputs.get("clean_reports") or {}
    if reports and not result.using_previous:
        st.markdown('<p class="ss-section">2 · What we cleaned</p>', unsafe_allow_html=True)
        st.caption(f"Source: {result.source}")
        c1, c2 = st.columns(2)
        with c1:
            _issues(reports["sales"], "Sales file")
        if reports.get("stock"):
            with c2:
                _issues(reports["stock"], "Stock list")
        products = result.outputs.get("products")
        if products is not None:
            est = int(products["cost_estimated"].sum())
            st.caption(
                f"{len(products)} products. Cost price estimated for {est} of them "
                "(from similar items, else 70% of price); see Assumptions."
            )

    headers = result.input_headers
    if not headers:
        return
    with st.container(border=True):
        section(
            "3 · Check column matching",
            "We matched your column names automatically. If "
            "one is wrong, pick the right column and run again. * = required.",
        )
        with st.form("mapping", border=False):
            tabs = st.tabs(["Sales file"] + (["Stock file"] if "stock" in headers else []))
            with tabs[0]:
                sales_map = _mapping_editor("sales", headers["sales"], SALES_FIELDS, SALES_REQUIRED)
            stock_map = None
            if "stock" in headers:
                with tabs[1]:
                    stock_map = _mapping_editor(
                        "stock", headers["stock"], STOCK_FIELDS, STOCK_REQUIRED
                    )
            go = st.form_submit_button("Apply mapping and run again", type="primary")
    if go:
        for picks in (sales_map, stock_map or []):
            used = [col for col, _ in picks]
            if len(used) != len(set(used)):
                st.error("Each of your columns can be used for one field only.")
                return
        st.session_state["overrides"] = {
            "sales": dict(sales_map),
            **({"stock": dict(stock_map)} if stock_map else {}),
        }
        r = rerun_current()
        if r.ok:
            st.success("Done: results updated with your column choices.")
        else:
            st.error(f"Still stopping at '{r.failed_stage}': {r.error}")
