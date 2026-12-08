"""Tests for exports and spreadsheet formula-injection protection (core.export)."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from openpyxl import load_workbook

from core.config import PipelineConfig
from core.export import (
    action_plan_csv,
    action_plan_table,
    action_plan_xlsx,
    reorder_by_supplier,
    sanitize_cell,
    sanitize_frame,
)
from core.pipeline import InputFile, clear_cache, load_demo_inputs, run_pipeline

TODAY = pd.Timestamp("2026-12-01")


@pytest.mark.parametrize(
    "raw,safe",
    [
        ('=HYPERLINK("http://x","y")', '\'=HYPERLINK("http://x","y")'),
        ("+cmd|' /C calc'!A0", "'+cmd|' /C calc'!A0"),
        ("-2+3", "'-2+3"),
        ("@SUM(A1)", "'@SUM(A1)"),
        ("\t=1", "'\t=1"),
        ("\r=1", "'\r=1"),
        ("Socks", "Socks"),
        ("", ""),
        (-5, -5),
        (3.2, 3.2),
        (None, None),
    ],
)
def test_sanitize_cell(raw, safe) -> None:
    assert sanitize_cell(raw) == safe


def test_sanitize_frame_text_only() -> None:
    df = pd.DataFrame({"name": ["=1+1", "ok"], "qty": [-3, 4], "=bad header": ["a", "b"]})
    out = sanitize_frame(df)
    assert out["name"].tolist() == ["'=1+1", "ok"]
    assert out["qty"].tolist() == [-3, 4]
    assert "'=bad header" in out.columns
    assert df["name"].iloc[0] == "=1+1"  # original untouched


@pytest.fixture(scope="module")
def malicious_result():
    """A sales file whose product/supplier names are formulas."""
    clear_cache()
    rows = ["Date,Item,Qty,Rate,Supplier"]
    for d in range(1, 29):
        rows.append(f'{d:02d}-11-2026,=HYPERLINK("http://evil"),3,100,@evil supplier')
        rows.append(f"{d:02d}-11-2026,Plain Socks,2,99,+cmd")
    r = run_pipeline(InputFile("s.csv", "\n".join(rows).encode()), today=TODAY)
    assert r.ok
    return r


def test_xlsx_has_no_live_formulas(malicious_result) -> None:
    data = action_plan_xlsx(
        malicious_result.outputs["decided"], malicious_result.report, PipelineConfig()
    )
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Summary", "Action plan", "Reorder by supplier", "Assumptions"]
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                assert cell.data_type != "f", f"formula in {ws.title}!{cell.coordinate}"
                if isinstance(cell.value, str):
                    assert not cell.value.startswith(("=", "+", "@")), cell.value
    names = [c.value for c in wb["Action plan"]["B"]][1:]
    assert any(v.startswith("'=HYPERLINK") for v in names)


def test_csv_sanitised(malicious_result) -> None:
    text = action_plan_csv(malicious_result.outputs["decided"]).decode("utf-8-sig")
    assert "'=HYPERLINK" in text and "\n=HYPERLINK" not in text and ",=HYPERLINK" not in text
    assert ",'@evil supplier" in text and ",'+cmd" in text


def test_demo_workbook_contents() -> None:
    clear_cache()
    sales, stock = load_demo_inputs()
    r = run_pipeline(sales, stock, today=TODAY)
    d = r.outputs["decided"]
    wb = load_workbook(io.BytesIO(action_plan_xlsx(d, r.report, PipelineConfig(), synthetic=True)))
    assert "SYNTHETIC" in str(wb["Summary"]["B2"].value)
    plan = action_plan_table(d)
    assert len(plan) == 150 and plan["Impact (Rs)"].is_monotonic_decreasing
    po = reorder_by_supplier(d)
    assert len(po) == int((d["action"] == "Reorder").sum())
    assert (po["Order qty"] > 0).all()
    assert po["Line cost (Rs)"].sum() == pytest.approx(r.report["cash_for_reorders"], rel=1e-3)
    assignments = wb["Assumptions"]
    assert assignments.max_row > 20


def test_reorder_by_supplier_empty() -> None:
    d = pd.DataFrame(
        {
            "action": ["Hold"],
            "supplier": ["S"],
            "sku": ["A"],
            "product_name": ["A"],
            "order_qty": [0.0],
            "unit_cost": [1.0],
        }
    )
    assert reorder_by_supplier(d).empty
