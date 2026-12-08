"""Headless UI tests (Streamlit AppTest): every screen renders and its controls work."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("STOCKSENSE_DB_PATH", str(tmp_path / "ui_runs.db"))


def _page(module: str) -> AppTest:
    def script(module: str, root: str) -> None:
        import importlib
        import sys

        sys.path.insert(0, root)
        importlib.import_module(f"ui.{module}").render()

    return AppTest.from_function(
        script, kwargs={"module": module, "root": str(ROOT)}, default_timeout=120
    )


def _clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def test_app_opens_on_dashboard_with_demo() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    _clean(at)
    assert not at.error
    labels = {m.label for m in at.metric}
    assert {
        "Cash stuck in dead stock",
        "Sales at risk from stock-outs",
        "Cash you can recover",
        "Inventory health",
    } <= labels
    assert all(m.value.startswith("Rs") for m in at.metric if "Cash" in m.label)


def test_products_filters_and_detail() -> None:
    at = _page("products_view").run()
    _clean(at)
    assert len(at.get("plotly_chart")) == 1 and {m.label for m in at.metric} >= {"Health"}
    at.multiselect[0].select("Dead").run()
    _clean(at)
    assert at.caption[0].value.startswith("19 of 150")
    assert [m.value for m in at.metric if m.label == "Health"] == ["Dead"]
    at.text_input[0].input("zzz-no-such-item").run()
    assert any("No products match" in i.value for i in at.info)


def test_pipeline_screen() -> None:
    at = _page("pipeline_view").run()
    _clean(at)
    assert any("Run history" in m.value for m in at.markdown)


def test_data_screen_mapping_form() -> None:
    at = _page("data_view").run()
    _clean(at)
    apply = lambda: next(b for b in at.button if b.label.startswith("Apply mapping"))  # noqa: E731
    apply().click().run()
    assert any("updated" in s.value for s in at.success)
    at.selectbox[0].set_value("Qty Sold")  # date and quantity from the same column
    apply().click().run()
    assert any("one field only" in e.value for e in at.error)


def test_settings_change_reruns_pipeline() -> None:
    at = _page("settings_view").run()
    _clean(at)
    at.slider[0].set_value(0.90)
    at.button[0].click().run()
    assert at.session_state["config"].reorder.service_level == 0.90
    at.number_input[2].set_value(40)
    at.number_input[3].set_value(60)
    at.button[0].click().run()
    assert any("fewer days" in e.value for e in at.error)


def _sales_only_page(module: str) -> AppTest:
    """A page whose session already holds a run on the demo sales file without stock."""

    def script(module: str, root: str) -> None:
        import importlib
        import sys

        sys.path.insert(0, root)
        import streamlit as st

        from core.pipeline import load_demo_inputs
        from ui.common import run_and_remember

        if "result" not in st.session_state:
            run_and_remember(load_demo_inputs()[0], None, demo=False)
        importlib.import_module(f"ui.{module}").render()

    return AppTest.from_function(
        script, kwargs={"module": module, "root": str(ROOT)}, default_timeout=120
    )


def test_dashboard_without_stock_list_invents_no_stock_figures() -> None:
    at = _sales_only_page("dashboard_view").run()
    _clean(at)
    assert any("No stock list was uploaded" in w.value for w in at.warning)
    labels = {m.label for m in at.metric}
    assert "Cash stuck in dead stock" not in labels and "Inventory health" not in labels
    assert {"Sales in the last 90 days", "Stop buying", "Count these first"} <= labels
    assert any("Count these first" in m.value for m in at.markdown)


def test_product_detail_without_stock_list() -> None:
    at = _sales_only_page("products_view").run()
    _clean(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["In stock"] == "Unknown" and metrics["Stock-out risk"] == "Unknown"
    assert metrics["Keep at least"].endswith("units")


def test_purchase_plan_screen() -> None:
    at = _page("purchase_view").run()
    _clean(at)
    metrics = {m.label: m.value for m in at.metric}
    assert {"Spend", "Profit protected", "Whole orders by risk"} <= set(metrics)
    at.number_input[0].set_value(0).run()
    _clean(at)
    assert any("too small" in i.value for i in at.info)


def test_purchase_plan_needs_stock_list() -> None:
    at = _sales_only_page("purchase_view").run()
    _clean(at)
    assert any("needs a stock list" in i.value for i in at.info)


def test_hostile_file_name_is_escaped_in_html() -> None:
    """A file name is shown inside raw HTML (the page header chip): it must be escaped."""

    def script(root: str) -> None:
        import sys

        sys.path.insert(0, root)
        import streamlit as st

        from core.pipeline import InputFile, load_demo_inputs
        from ui import dashboard_view
        from ui.common import run_and_remember

        if "result" not in st.session_state:
            data = load_demo_inputs()[0].data
            run_and_remember(InputFile("<img src=x onerror=alert(1)>.csv", data), None, False)
        dashboard_view.render()

    at = AppTest.from_function(script, kwargs={"root": str(ROOT)}, default_timeout=120).run()
    _clean(at)
    html_blocks = [m.value for m in at.markdown if "ss-header" in m.value]
    assert html_blocks and all("<img" not in h for h in html_blocks)
    assert any("&lt;img src=x onerror=alert(1)&gt;" in h for h in html_blocks), html_blocks


def test_every_chart_has_a_table_view() -> None:
    at = _page("dashboard_view").run()
    _clean(at)
    n_charts = len(at.get("plotly_chart"))
    tables = [e for e in at.expander if e.label == "Show this chart as a table"]
    assert n_charts == 2 and len(tables) == n_charts
