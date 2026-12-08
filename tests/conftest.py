"""Shared test fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a frame the way an owner's export would arrive."""
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture
def messy_sales() -> pd.DataFrame:
    """Small raw (all-text) sales table with typical problems."""
    return pd.DataFrame(
        {
            "Bill Dt": [
                "01-11-2026",
                "02-11-2026",
                "02-11-2026",
                "",
                "31-02-2026",
                "05-11-2026",
                "06-11-2026",
            ],
            "Item Code": ["A1", "A1", "A1", "B2", "B2", "B2", "C3"],
            "Item Name": ["Socks", "Socks", "Socks", "Belt", "Belt", "Belt", "Cap"],
            "Quantity": ["2", "3", "3", "1", "1", "-1", "4"],
            "Rate": ["Rs 99", "99.00", "99.00", "399", "399", "399", ""],
        }
    )
