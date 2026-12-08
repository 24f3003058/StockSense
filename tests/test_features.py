"""Tests for per-item demand features (core.features)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from core.cleaning import HEADER_HINT_WORDS, build_products, clean_sales, clean_stock
from core.config import FeatureConfig
from core.features import analysis_date, compute_features, demand_pattern, weekly_series
from core.ingest import read_table
from tests.conftest import DATA

AS_OF = pd.Timestamp("2026-11-30")


def _sales(rows: list[tuple[str, str, float]], price: float = 100.0) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "sku", "qty"])
    df["date"] = pd.to_datetime(df["date"])
    df["unit_price"] = price
    return df


def _products(skus: list[str], stock: list[float] | None = None) -> pd.DataFrame:
    stock = stock or [0.0] * len(skus)
    return pd.DataFrame(
        {
            "sku": skus,
            "product_name": skus,
            "category": "C",
            "supplier": "S",
            "unit_price": 100.0,
            "unit_cost": 60.0,
            "stock_on_hand": stock,
            "lead_time_days": 7.0,
            "price_estimated": False,
            "cost_estimated": False,
            "stock_known": True,
        }
    )


def test_weekly_buckets_end_on_as_of() -> None:
    s = _sales([("2026-11-30", "A", 1), ("2026-11-24", "A", 2), ("2026-11-23", "A", 4)])
    w = weekly_series(s, AS_OF, weeks=3)
    assert list(w.columns) == [AS_OF - pd.Timedelta(days=14), AS_OF - pd.Timedelta(days=7), AS_OF]
    assert w.loc["A"].tolist() == [0.0, 4.0, 3.0]


def test_weekly_series_reindexes_unsold_items() -> None:
    s = _sales([("2026-11-30", "A", 1)])
    w = weekly_series(s, AS_OF, 2, skus=pd.Index(["A", "B"]))
    assert w.loc["B"].sum() == 0


def test_new_item_speed_uses_its_own_age() -> None:
    # First sale 4 days before as_of -> 5-day window, 10 units -> 2 per day.
    s = _sales(
        [
            ("2026-11-26", "N", 4),
            ("2026-11-30", "N", 6),
            ("2026-01-01", "O", 1),
            ("2026-11-30", "O", 1),
        ]
    )
    f = compute_features(s, _products(["N", "O"])).set_index("sku")
    assert f.loc["N", "window_days"] == 5
    assert f.loc["N", "avg_daily_demand"] == pytest.approx(2.0)
    assert f.loc["O", "window_days"] == 90


def test_daily_std_includes_zero_days() -> None:
    s = _sales([("2026-11-01", "A", 3), ("2026-11-10", "A", 5), ("2026-11-30", "A", 2)])
    f = compute_features(s, _products(["A"]), FeatureConfig(demand_window_days=90)).set_index("sku")
    days = np.zeros(30)  # first sale 1 Nov -> 30-day window
    days[[0, 9, 29]] = [3, 5, 2]
    assert f.loc["A", "avg_daily_demand"] == pytest.approx(days.mean())
    assert f.loc["A", "daily_std"] == pytest.approx(days.std(ddof=1))


def test_never_sold_item_and_cover() -> None:
    s = _sales([("2026-11-30", "A", 10)])
    f = compute_features(s, _products(["A", "Z", "E"], stock=[5, 40, 0])).set_index("sku")
    assert bool(f.loc["Z", "never_sold"]) and np.isnan(f.loc["Z", "days_since_last_sale"])
    assert f.loc["Z", "days_of_cover"] == np.inf
    assert f.loc["A", "days_of_cover"] == pytest.approx(0.5)  # 5 units / 10 per day
    assert f.loc["E", "days_of_cover"] == 0.0
    assert f.loc["Z", "stock_value_cost"] == pytest.approx(40 * 60)
    assert f.loc["A", "margin_pct"] == pytest.approx(0.4)


def test_days_since_last_sale_and_as_of() -> None:
    s = _sales([("2026-10-31", "A", 1), ("2026-11-30", "B", 1)])
    assert analysis_date(s) == AS_OF
    f = compute_features(s, _products(["A", "B"])).set_index("sku")
    assert f.loc["A", "days_since_last_sale"] == 30
    assert f.loc["B", "days_since_last_sale"] == 0


@pytest.mark.parametrize(
    "adi,cv2,pattern",
    [
        (1.0, 0.2, "smooth"),
        (1.0, 0.8, "erratic"),
        (2.0, 0.2, "intermittent"),
        (2.0, 0.8, "lumpy"),
        (np.inf, 0.0, "none"),
    ],
)
def test_demand_pattern(adi: float, cv2: float, pattern: str) -> None:
    assert demand_pattern(adi, cv2) == pattern


def test_intermittent_item_detected() -> None:
    rows = [(str((AS_OF - pd.Timedelta(weeks=k)).date()), "I", 3) for k in range(0, 40, 4)]
    f = compute_features(_sales(rows), _products(["I"])).set_index("sku")
    assert f.loc["I", "adi"] > 1.32
    assert f.loc["I", "demand_pattern"] == "intermittent"


def test_features_fast_on_large_input() -> None:
    rng = np.random.default_rng(0)
    n, skus = 60_000, [f"S{i:04d}" for i in range(1_000)]
    s = pd.DataFrame(
        {
            "date": AS_OF - pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
            "sku": rng.choice(skus, n),
            "qty": rng.integers(1, 5, n).astype(float),
            "unit_price": 100.0,
        }
    )
    t = time.perf_counter()
    f = compute_features(s, _products(skus))
    assert len(f) == 1_000
    assert time.perf_counter() - t < 5


@pytest.fixture(scope="module")
def sample_features() -> pd.DataFrame:
    s = clean_sales(
        read_table((DATA / "sample_sales.csv").read_bytes(), "s.csv").frame,
        today=pd.Timestamp("2026-12-01"),
    ).data
    k = clean_stock(
        read_table(
            (DATA / "sample_stock.csv").read_bytes(), "k.csv", known_words=HEADER_HINT_WORDS
        ).frame
    ).data
    prod, _ = build_products(s, k)
    return compute_features(s, prod)


def test_sample_features_sane(sample_features: pd.DataFrame) -> None:
    f = sample_features
    assert len(f) == 150 and f["sku"].is_unique
    assert (f["avg_daily_demand"] >= 0).all() and (f["daily_std"] >= 0).all()
    assert f["as_of"].iloc[0] == AS_OF
    assert {"smooth", "intermittent"} <= set(f["demand_pattern"])
