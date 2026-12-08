"""Tests for column mapping, value parsing and cleaning (core.cleaning)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from core.cleaning import (
    CleaningError,
    build_products,
    clean_sales,
    clean_stock,
    map_columns,
    normalise_header,
    parse_dates,
    parse_numbers,
)
from core.config import Assumptions, CleaningConfig
from core.ingest import read_table
from tests.conftest import DATA, to_csv_bytes

TODAY = pd.Timestamp("2026-12-01")


# --------------------------------------------------------------- mapping ----


@pytest.mark.parametrize(
    "header,field",
    [
        ("Qty", "qty"),
        ("Quantity", "qty"),
        ("Units", "qty"),
        ("Qty Sold (Pcs)", "qty"),
        ("UNITS_SOLD", "qty"),
        ("Bill Date", "date"),
        ("Invoice Date", "date"),
        ("Item Code", "sku"),
        ("SKU", "sku"),
        ("Barcode", "sku"),
        ("Item Name", "product_name"),
        ("Particulars", "product_name"),
        ("MRP", "unit_price"),
        ("Selling Price (₹)", "unit_price"),
        ("Purchase Rate", "unit_cost"),
        ("Closing Stock", "stock_on_hand"),
        ("Supplier Name", "supplier"),
        ("Lead Time (days)", "lead_time_days"),
    ],
)
def test_synonyms_map_to_fields(header: str, field: str) -> None:
    assert map_columns([header]).mapping == {header: field}


@pytest.mark.parametrize(
    "header,field", [("Quantiy", "qty"), ("Prodct Name", "product_name"), ("Supplir", "supplier")]
)
def test_typos_map_fuzzily(header: str, field: str) -> None:
    cm = map_columns([header])
    assert cm.mapping.get(header) == field
    assert cm.scores[header] < 1.0


def test_mapping_is_one_to_one_and_prefers_exact() -> None:
    cm = map_columns(["Qty", "Quantity Sold", "Remarks"])
    assert cm.mapping == {"Qty": "qty"}
    assert set(cm.unmapped) == {"Quantity Sold", "Remarks"}


def test_stock_and_sold_qty_are_not_confused() -> None:
    cm = map_columns(["Sold Qty", "Closing Stock Qty"])
    assert cm.mapping["Sold Qty"] == "qty"
    assert cm.mapping["Closing Stock Qty"] == "stock_on_hand"


def test_uci_online_retail_headers() -> None:
    """Headers of the public UCI Online Retail II export: StockCode is the item code."""
    cm = map_columns(
        [
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country",
        ]
    )
    assert cm.mapping["StockCode"] == "sku"
    assert cm.mapping["Description"] == "product_name"
    assert cm.mapping["InvoiceDate"] == "date"
    assert "stock_on_hand" not in cm.mapping.values()


def test_unrelated_headers_are_left_unmapped() -> None:
    assert map_columns(["Remarks", "Salesman", "GSTIN"]).mapping == {}


def test_override_wins() -> None:
    cm = map_columns(["Pieces", "Value"], override={"Value": "unit_price"})
    assert cm.mapping["Value"] == "unit_price"


def test_normalise_header() -> None:
    assert normalise_header("  Qty (Pcs.) ") == "qty pcs"
    assert normalise_header("Rate_₹") == "rate"


# --------------------------------------------------------------- parsing ----


def test_parse_numbers_indian_formats() -> None:
    s = pd.Series(["₹1,25,000.50", "Rs. 450/-", "(5)", "12 pcs", "", "abc", "INR 99"])
    out = parse_numbers(s)
    assert out.iloc[0] == 125000.50
    assert out.iloc[1] == 450
    assert out.iloc[2] == -5
    assert out.iloc[3] == 12
    assert np.isnan(out.iloc[4]) and np.isnan(out.iloc[5])
    assert out.iloc[6] == 99


def test_parse_dates_dayfirst_and_variants() -> None:
    s = pd.Series(
        [
            "05-11-2026",
            "2026-11-05",
            "05/11/2026",
            "5 Nov 2026",
            "05.11.26",
            "46331",
            "2026-11-05T10:30:00",
            "05-11-2026 14:05",
            pd.Timestamp("2026-11-05"),
        ]
    )
    out = parse_dates(s, dayfirst=True)
    assert (out == pd.Timestamp("2026-11-05")).all(), out.tolist()


def test_parse_dates_invalid_become_nat() -> None:
    out = parse_dates(pd.Series(["31-02-2026", "hello", "", None, "123"]))
    assert out.isna().all()


def test_parse_dates_monthfirst_option() -> None:
    out = parse_dates(pd.Series(["11/05/2026"]), dayfirst=False)
    assert out.iloc[0] == pd.Timestamp("2026-11-05")


# ---------------------------------------------------------- clean_sales ----


def test_clean_sales_reports_every_change(messy_sales: pd.DataFrame) -> None:
    res = clean_sales(messy_sales, today=TODAY)
    r = res.report
    assert r.issues["duplicate_rows_removed"] == 1
    assert r.issues["missing_date"] == 1
    assert r.issues["unreadable_date"] == 1
    assert r.issues["returns_excluded"] == 1
    assert r.rows_in == 7 and r.rows_out == len(res.data) == 3
    assert set(res.data["sku"]) == {"A1", "C3"}
    assert (res.data["qty"] > 0).all()
    assert res.data["date"].dtype.kind == "M"
    assert r.warnings  # owner-facing sentences exist


def test_price_filled_from_item_median() -> None:
    raw = pd.DataFrame(
        {
            "Date": ["01-11-2026", "02-11-2026", "03-11-2026"],
            "SKU": ["A", "A", "A"],
            "Qty": ["1", "1", "1"],
            "Rate": ["100", "", "120"],
        }
    )
    res = clean_sales(raw, today=TODAY)
    assert res.data["unit_price"].iloc[1] == 110
    assert res.report.issues["prices_filled"] == 1


def test_price_derived_from_amount() -> None:
    raw = pd.DataFrame(
        {"Date": ["01-11-2026"], "SKU": ["A"], "Qty": ["4"], "Net Amount": ["1,000"]}
    )
    assert clean_sales(raw, today=TODAY).data["unit_price"].iloc[0] == 250


def test_future_dates_dropped() -> None:
    raw = pd.DataFrame({"Date": ["01-11-2026", "01-06-2030"], "SKU": ["A", "A"], "Qty": ["1", "1"]})
    res = clean_sales(raw, today=TODAY)
    assert len(res.data) == 1 and res.report.issues["future_dates"] == 1


def test_duplicates_kept_when_disabled() -> None:
    raw = pd.DataFrame({"Date": ["01-11-2026"] * 2, "SKU": ["A"] * 2, "Qty": ["1"] * 2})
    res = clean_sales(raw, CleaningConfig(drop_exact_duplicates=False), today=TODAY)
    assert len(res.data) == 2


def test_name_used_when_no_code_column() -> None:
    raw = pd.DataFrame({"Date": ["01-11-2026"], "Item Name": ["Socks"], "Qty": ["1"]})
    res = clean_sales(raw, today=TODAY)
    assert res.data["sku"].iloc[0] == "Socks"


def test_missing_required_column_gives_plain_message() -> None:
    raw = pd.DataFrame({"Item Code": ["A"], "Qty": ["1"]})
    with pytest.raises(CleaningError, match="needs a column for a date"):
        clean_sales(raw, today=TODAY)


def test_empty_table_rejected() -> None:
    with pytest.raises(CleaningError):
        clean_sales(pd.DataFrame(columns=["Date", "SKU", "Qty"]), today=TODAY)


def test_all_rows_invalid_rejected() -> None:
    raw = pd.DataFrame({"Date": ["", "xx"], "SKU": ["A", "B"], "Qty": ["1", "-2"]})
    with pytest.raises(CleaningError, match="No usable sales rows"):
        clean_sales(raw, today=TODAY)


def test_single_product_single_row() -> None:
    raw = pd.DataFrame({"Date": ["01-11-2026"], "SKU": ["A"], "Qty": ["3"], "Rate": ["50"]})
    res = clean_sales(raw, today=TODAY)
    assert len(res.data) == 1
    prod, _ = build_products(res.data, None)
    assert len(prod) == 1 and prod["unit_price"].iloc[0] == 50


def test_large_file_is_fast() -> None:
    """60k rows must ingest and clean comfortably (target: well under 10 s)."""
    rng = np.random.default_rng(0)
    n = 60_000
    dates = pd.date_range("2025-12-01", "2026-11-30").strftime("%d-%m-%Y")
    raw = pd.DataFrame(
        {
            "Bill Date": rng.choice(dates, n),
            "Item Code": rng.choice([f"S{i}" for i in range(400)], n),
            "Qty": rng.integers(1, 9, n).astype(str),
            "Rate": rng.integers(50, 900, n).astype(str),
        }
    )
    t = time.perf_counter()
    res = clean_sales(read_table(to_csv_bytes(raw), "big.csv").frame, today=TODAY)
    elapsed = time.perf_counter() - t
    assert res.report.rows_out > 50_000
    assert elapsed < 10, f"took {elapsed:.1f}s"


# ---------------------------------------------------------- clean_stock ----


def test_clean_stock_rules() -> None:
    raw = pd.DataFrame(
        {"Item Code": ["A", "B", "B", "C", ""], "Closing Stock": ["10", "-3", "5", "", "4"]}
    )
    res = clean_stock(raw)
    stock = res.data.set_index("sku")["stock_on_hand"]
    assert stock["B"] == 5  # last duplicate kept
    assert stock["C"] == 0  # blank -> 0
    assert res.report.issues["duplicate_items"] == 1
    assert res.report.issues["missing_item"] == 1
    assert (res.data["stock_on_hand"] >= 0).all()


def test_negative_stock_clipped() -> None:
    res = clean_stock(pd.DataFrame({"SKU": ["A"], "Stock": ["-4"]}))
    assert res.data["stock_on_hand"].iloc[0] == 0
    assert res.report.issues["negative_stock"] == 1


# ------------------------------------------------------- build_products ----


def test_build_products_fills_and_flags() -> None:
    sales = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-01"] * 3),
            "sku": ["A", "B", "C"],
            "qty": [1.0, 1.0, 1.0],
            "unit_price": [100.0, 200.0, np.nan],
        }
    )
    stock = pd.DataFrame(
        {
            "sku": ["A", "B", "D"],
            "stock_on_hand": [5.0, 0.0, 9.0],
            "unit_cost": [60.0, np.nan, 10.0],
            "category": ["X", "X", "Y"],
            "lead_time_days": [3.0, np.nan, np.nan],
        }
    )
    prod, warnings = build_products(sales, stock, Assumptions(default_lead_time_days=9))
    p = prod.set_index("sku")
    assert set(p.index) == {"A", "B", "C", "D"}
    assert p.loc["B", "cost_estimated"] and p.loc["B", "unit_cost"] == pytest.approx(
        120
    )  # 60% ratio of A
    assert not p.loc["A", "cost_estimated"]
    assert p.loc["C", "stock_on_hand"] == 0 and p.loc["C", "price_estimated"]
    assert p.loc["B", "lead_time_days"] == 9 and p.loc["A", "lead_time_days"] == 3
    assert p.loc["C", "category"] == "Uncategorised"
    assert any("no sales" in w for w in warnings)
    assert any("missing from the stock list" in w for w in warnings)


def test_build_products_without_stock_warns() -> None:
    sales = pd.DataFrame(
        {"date": pd.to_datetime(["2026-11-01"]), "sku": ["A"], "qty": [1.0], "unit_price": [100.0]}
    )
    prod, warnings = build_products(sales, None)
    assert prod["unit_cost"].iloc[0] == pytest.approx(70)  # default cost ratio
    assert not prod["stock_known"].iloc[0]
    assert any("No stock quantities" in w for w in warnings)


# ------------------------------------------------------------ demo data ----


def test_sample_data_is_small_and_cleans() -> None:
    sales_path, stock_path = DATA / "sample_sales.csv", DATA / "sample_stock.csv"
    assert sales_path.stat().st_size + stock_path.stat().st_size < 1_000_000
    from core.cleaning import HEADER_HINT_WORDS

    s = clean_sales(read_table(sales_path.read_bytes(), "s.csv").frame, today=TODAY)
    k = clean_stock(
        read_table(stock_path.read_bytes(), "k.csv", known_words=HEADER_HINT_WORDS).frame
    )
    prod, _ = build_products(s.data, k.data)
    assert len(prod) == 150
    assert s.report.rows_out > 15_000
    assert s.data["date"].max() == pd.Timestamp("2026-11-30")


def test_generator_is_deterministic() -> None:
    from data.generate_sample import generate

    a, sa = generate(7)
    b, sb = generate(7)
    pd.testing.assert_frame_equal(a, b)
    assert sa == sb
