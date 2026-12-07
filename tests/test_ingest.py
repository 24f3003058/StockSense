"""Tests for safe upload reading (core.ingest)."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from core.cleaning import HEADER_HINT_WORDS
from core.config import IngestLimits
from core.ingest import IngestError, read_table, validate_image


def test_reads_csv_as_text() -> None:
    res = read_table(b"Date,Qty\n01-11-2026,007\n", "s.csv")
    assert list(res.frame.columns) == ["Date", "Qty"]
    assert res.frame.iloc[0]["Qty"] == "007"  # no type guessing


def test_semicolon_delimiter_sniffed() -> None:
    res = read_table(b"Date;Qty;Rate\n01-11-2026;2;99\n02-11-2026;1;99\n", "s.csv")
    assert list(res.frame.columns) == ["Date", "Qty", "Rate"]
    assert len(res.frame) == 2


def test_title_lines_above_header_are_skipped() -> None:
    data = b"My Shop Pvt Ltd\nSales Register Nov\nBill Date,Item Code,Qty\n01-11-2026,A,1\n"
    res = read_table(data, "s.csv", known_words=HEADER_HINT_WORDS)
    assert res.header_row == 2
    assert list(res.frame.columns) == ["Bill Date", "Item Code", "Qty"]
    assert res.warnings


@pytest.mark.parametrize("name", ["data.exe", "data.pkl", "data.xlsm", "data.json", "noext"])
def test_rejects_disallowed_extensions(name: str) -> None:
    with pytest.raises(IngestError, match="not a supported file type"):
        read_table(b"a,b\n1,2\n", name)


def test_rejects_empty_file() -> None:
    with pytest.raises(IngestError, match="empty"):
        read_table(b"", "s.csv")


def test_header_only_file_rejected() -> None:
    with pytest.raises(IngestError, match="no data rows"):
        read_table(b"Date,Qty\n", "s.csv")


def test_rejects_oversized_file() -> None:
    limits = IngestLimits(max_table_bytes=100)
    with pytest.raises(IngestError, match="larger than"):
        read_table(b"a,b\n" + b"1,2\n" * 100, "s.csv", limits)


def test_rejects_too_many_rows() -> None:
    limits = IngestLimits(max_rows=10)
    with pytest.raises(IngestError, match="rows; the limit"):
        read_table(b"a,b\n" + b"1,2\n" * 11, "s.csv", limits)


def test_fake_xlsx_rejected() -> None:
    with pytest.raises(IngestError, match="real .xlsx"):
        read_table(b"Date,Qty\n1,2\n", "s.xlsx")


def test_xlsx_formulas_are_not_evaluated() -> None:
    buf = io.BytesIO()
    pd.DataFrame({"Date": ["01-11-2026"], "Qty": ["=1+1"]}).to_excel(buf, index=False)
    res = read_table(buf.getvalue(), "s.xlsx")
    # openpyxl returns only the cached result; it never evaluates the formula.
    value = res.frame.iloc[0]["Qty"]
    assert value != 2 and (pd.isna(value) or value == "=1+1")


def test_duplicate_headers_are_made_unique() -> None:
    res = read_table(b"Qty,Qty\n1,2\n", "s.csv")
    assert list(res.frame.columns) == ["Qty", "Qty_1"]


def test_validate_image_accepts_png_and_rejects_spoof() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
    assert validate_image(png, "a.png") == "image/png"
    with pytest.raises(IngestError):
        validate_image(png, "a.jpg")  # extension does not match content
    with pytest.raises(IngestError):
        validate_image(b"GIF89a....", "a.png")
    with pytest.raises(IngestError, match="not a supported"):
        validate_image(png, "a.svg")
    with pytest.raises(IngestError, match="larger"):
        validate_image(png + b"0" * 200, "a.png", IngestLimits(max_image_bytes=100))
