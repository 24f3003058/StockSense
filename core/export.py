"""Exports: the action plan as an Excel workbook or CSV, safe to open.

Spreadsheet formula injection: a product or supplier name such as
``=HYPERLINK(...)`` or ``+cmd|...`` from an uploaded file would run as a
formula when the export is opened. Every *text* cell that starts with
``=``, ``+``, ``-``, ``@``, tab or carriage return is prefixed with an
apostrophe so Excel shows it as text. Numbers are left as numbers.
"""

from __future__ import annotations

import io
from dataclasses import asdict, is_dataclass
from typing import Any

import pandas as pd

from core.actions import IMPACT_LABELS
from core.formatting import inr

NEEDS_STOCK = "Needs a stock list"


def _text_len(col: pd.Series) -> pd.Series:
    """Displayed text length per cell (blank cells count as 0)."""
    return col.astype(object).where(col.notna(), "").astype(str).str.len()


def _money(report: dict, key: str) -> str:
    """Rupee figure from the report, or a note when it needs a stock count."""
    if not report.get("stock_known", True):
        return NEEDS_STOCK
    return inr(report.get(key, 0))


FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

PLAN_COLUMNS = {
    "sku": "Item code",
    "product_name": "Product",
    "category": "Category",
    "supplier": "Supplier",
    "health": "Health",
    "abc": "ABC",
    "xyz": "XYZ",
    "action_label": "Action",
    "order_qty": "Order qty",
    "discount_pct": "Discount",
    "cash_needed": "Cash needed (Rs)",
    "impact_type": "Impact means",
    "impact_value": "Impact (Rs)",
    "reason": "Why",
    "impact_text": "Impact detail",
    "stock_on_hand": "Stock",
    "unit_price": "Price (Rs)",
    "unit_cost": "Cost (Rs)",
    "forecast_daily": "Forecast units/day",
    "stockout_prob": "Stock-out chance",
    "days_since_last_sale": "Days since last sale",
}


def sanitize_cell(value: Any) -> Any:
    """Neutralise text that a spreadsheet would treat as a formula."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with every text cell (and header) sanitised."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(sanitize_cell)
    out.columns = [sanitize_cell(str(c)) for c in out.columns]
    return out


def action_plan_table(decided: pd.DataFrame) -> pd.DataFrame:
    """Owner-facing action plan: one row per product, biggest impact first."""
    cols = [c for c in PLAN_COLUMNS if c in decided.columns]
    t = decided[cols].copy()
    t["health"] = t["health"].astype(str)
    if "impact_type" in t:
        t["impact_type"] = t["impact_type"].map(IMPACT_LABELS).fillna("-")
    t = t.sort_values("impact_value", ascending=False, kind="mergesort")
    for c in ("cash_needed", "impact_value", "unit_price", "unit_cost"):
        if c in t:
            t[c] = t[c].round(0)
    if "forecast_daily" in t:
        t["forecast_daily"] = t["forecast_daily"].round(2)
    if "stockout_prob" in t:
        t["stockout_prob"] = t["stockout_prob"].round(3)
    return t.rename(columns=PLAN_COLUMNS).reset_index(drop=True)


def _summary_rows(report: dict) -> pd.DataFrame:
    rows = [
        ("As of", report.get("as_of", "")),
        ("Products", report.get("items", 0)),
        (
            "Health score (0-100)",
            report.get("health_score") if report.get("stock_known", True) else NEEDS_STOCK,
        ),
        ("Capital in dead stock", _money(report, "capital_blocked_dead")),
        ("Capital in slow stock", _money(report, "capital_blocked_slow")),
        ("Sales at risk from stock-outs", _money(report, "revenue_at_risk")),
        ("Cash recoverable (discount / liquidate)", _money(report, "recoverable_cash")),
        ("Cash needed for reorders", _money(report, "cash_for_reorders")),
        ("Forecast accuracy", report.get("forecast_text", "")),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def _assumption_rows(config: Any) -> pd.DataFrame:
    if config is None:
        return pd.DataFrame(columns=["Setting", "Value"])
    data = asdict(config) if is_dataclass(config) else dict(config)
    rows = []
    for group, values in data.items():
        if isinstance(values, dict):
            for k, v in values.items():
                rows.append((f"{group}.{k}", str(v)))
        else:
            rows.append((group, str(values)))
    return pd.DataFrame(rows, columns=["Setting", "Value"])


def reorder_by_supplier(decided: pd.DataFrame) -> pd.DataFrame:
    """Reorder lines grouped by supplier (draft only; nothing is sent)."""
    r = decided[decided["action"] == "Reorder"]
    if r.empty:
        return pd.DataFrame(
            columns=[
                "Supplier",
                "Item code",
                "Product",
                "Order qty",
                "Unit cost (Rs)",
                "Line cost (Rs)",
            ]
        )
    t = pd.DataFrame(
        {
            "Supplier": r["supplier"].astype(str),
            "Item code": r["sku"].astype(str),
            "Product": r["product_name"].astype(str),
            "Order qty": r["order_qty"].astype(int),
            "Unit cost (Rs)": r["unit_cost"].round(2),
            "Line cost (Rs)": (r["order_qty"] * r["unit_cost"]).round(0),
        }
    )
    return t.sort_values(["Supplier", "Line cost (Rs)"], ascending=[True, False]).reset_index(
        drop=True
    )


def action_plan_xlsx(
    decided: pd.DataFrame, report: dict, config: Any = None, synthetic: bool = False
) -> bytes:
    """Workbook: Summary, Action plan, Reorder by supplier, Assumptions."""
    buf = io.BytesIO()
    summary = _summary_rows(report)
    if synthetic:
        summary = pd.concat(
            [
                pd.DataFrame(
                    [("NOTE", "SYNTHETIC demo data - not a real shop")], columns=summary.columns
                ),
                summary,
            ]
        )
    sheets = {
        "Summary": summary,
        "Action plan": action_plan_table(decided),
        "Reorder by supplier": reorder_by_supplier(decided),
        "Assumptions": _assumption_rows(config),
    }
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        for name, df in sheets.items():
            safe = sanitize_frame(df)
            safe.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            for i, col in enumerate(safe.columns, 1):
                width = min(
                    60,
                    max(
                        10,
                        int(_text_len(safe[col]).quantile(0.9) if len(safe) else 10),
                        len(str(col)) + 2,
                    ),
                )
                ws.column_dimensions[ws.cell(1, i).column_letter].width = width
            ws.freeze_panes = "A2"
    return buf.getvalue()


def action_plan_csv(decided: pd.DataFrame) -> bytes:
    """Same action plan as UTF-8 CSV (with BOM so Excel shows the rupee text correctly)."""
    return sanitize_frame(action_plan_table(decided)).to_csv(index=False).encode("utf-8-sig")
