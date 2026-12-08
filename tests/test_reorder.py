"""Tests for safety stock, reorder point, EOQ and stock-out risk (core.reorder)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core.classification import classify
from core.config import ReorderConfig
from core.reorder import (
    days_until_stockout,
    eoq,
    reorder_plan,
    reorder_point,
    risk_text,
    safety_stock,
    stockout_probability,
    z_from_service_level,
)
from tests.test_features import sample_features  # noqa: F401  (shared fixture)


def test_z_values() -> None:
    assert z_from_service_level(0.95) == pytest.approx(1.6449, abs=1e-4)
    assert z_from_service_level(0.5) == pytest.approx(0.0)
    for bad in (0.3, 1.0, 1.2):
        with pytest.raises(ValueError):
            z_from_service_level(bad)


def test_safety_stock_and_rop() -> None:
    ss = safety_stock(1.645, 2.0, 9.0)
    assert ss == pytest.approx(1.645 * 2 * 3)
    assert reorder_point(5.0, 4.0, 10.0) == pytest.approx(30.0)
    assert safety_stock(1.645, 0.0, 9.0) == 0.0


def test_eoq_formula() -> None:
    # D=1200/yr, S=100, c=50, h=24 % -> sqrt(2*1200*100/12) = 141.42
    assert eoq(1200, 100, 50, 0.24) == pytest.approx(math.sqrt(20_000))
    assert eoq(0, 100, 50, 0.24) == 0.0
    assert eoq(1200, 100, 0, 0.24) == 0.0


def test_stockout_probability_poisson_exact() -> None:
    # var == mean -> Poisson; stock 0 -> P(demand >= 1) = 1 - e^-mean
    p = stockout_probability(0, 0.5, math.sqrt(0.5), 4)
    assert p == pytest.approx(1 - math.exp(-2.0))
    p3 = stockout_probability(3, 0.5, math.sqrt(0.5), 4)
    assert p3 == pytest.approx(stats.poisson.sf(3, 2.0))


def test_stockout_probability_negative_binomial_matches_simulation() -> None:
    mean, var, stock = 6.0, 18.0, 8  # over-dispersed
    p = float(stockout_probability(stock, mean / 3, math.sqrt(var / 3), 3))
    r = mean**2 / (var - mean)
    draws = np.random.default_rng(7).negative_binomial(r, r / (r + mean), 200_000)
    assert p == pytest.approx((draws > stock).mean(), abs=0.005)


def test_stockout_probability_edges_and_monotonic() -> None:
    assert stockout_probability(10, 0.0, 0.0, 7) == 0.0
    assert stockout_probability(10_000, 2.0, 1.0, 7) == pytest.approx(0.0, abs=1e-12)
    stocks = np.arange(0, 40)
    p = stockout_probability(stocks, 2.0, 2.5, 7)
    assert np.all(np.diff(p) <= 1e-12) and p[0] > 0.99
    horizons = np.array([1, 3, 7, 14, 30])
    ph = stockout_probability(10, 1.0, 1.5, horizons)
    assert np.all(np.diff(ph) >= 0)
    assert np.all((p >= 0) & (p <= 1))


def test_days_until_stockout_and_text() -> None:
    assert days_until_stockout(30, 5).tolist() == 6.0
    assert days_until_stockout(30, 0) == np.inf
    assert risk_text(0.853, 6) == "85% chance of stock-out within 6 days"
    assert risk_text(0.001, 6).startswith("Under 1%")
    assert risk_text(0.998, 3).startswith("Over 99%")
    assert risk_text(1.0, 3).startswith("100%")


def _items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sku": ["low", "high", "none"],
            "avg_daily_demand": [4.0, 1.0, 0.0],
            "daily_std": [2.0, 1.0, 0.0],
            "lead_time_days": [4.0, 4.0, 7.0],
            "stock_on_hand": [10.0, 100.0, 20.0],
            "unit_cost": [50.0, 50.0, 50.0],
        }
    )


def test_reorder_plan_cover_method() -> None:
    cfg = ReorderConfig(service_level=0.95, order_method="cover", target_cover_days=30)
    r = reorder_plan(_items(), cfg).set_index("sku")
    z = z_from_service_level(0.95)
    ss = z * 2.0 * 2.0
    assert r.loc["low", "safety_stock"] == pytest.approx(ss)
    assert r.loc["low", "reorder_point"] == pytest.approx(16 + ss)
    assert bool(r.loc["low", "needs_reorder"])
    assert r.loc["low", "suggested_order_qty"] == math.ceil(4 * 34 + ss - 10)
    assert r.loc["low", "order_value_cost"] == r.loc["low", "suggested_order_qty"] * 50
    assert not r.loc["high", "needs_reorder"] and r.loc["high", "suggested_order_qty"] == 0
    assert not r.loc["none", "needs_reorder"] and r.loc["none", "stockout_prob"] == 0
    assert r.loc["low", "risk_horizon_days"] == 4  # defaults to lead time
    assert "reorder point" in r.loc["low", "reorder_reason"]
    assert r.loc["low", "stockout_prob"] > r.loc["high", "stockout_prob"]


def test_reorder_plan_eoq_method_and_horizon() -> None:
    cfg = ReorderConfig(
        order_method="eoq", ordering_cost=300, holding_cost_rate=0.24, risk_horizon_days=10
    )
    r = reorder_plan(_items(), cfg).set_index("sku")
    q = eoq(365 * 4, 300, 50, 0.24)
    assert r.loc["low", "suggested_order_qty"] == math.ceil(q)
    assert (r["risk_horizon_days"] == 10).all()


def test_reorder_plan_rejects_bad_method() -> None:
    with pytest.raises(ValueError):
        reorder_plan(_items(), ReorderConfig(order_method="magic"))


def test_reorder_plan_accepts_forecast_columns() -> None:
    items = _items().assign(fc=[0.0, 50.0, 0.0], fc_sd=[0.0, 5.0, 0.0])
    r = reorder_plan(items, demand_col="fc", sigma_col="fc_sd").set_index("sku")
    assert bool(r.loc["high", "needs_reorder"]) and not r.loc["low", "needs_reorder"]


def test_higher_service_level_means_more_safety_stock() -> None:
    lo = reorder_plan(_items(), ReorderConfig(service_level=0.90))
    hi = reorder_plan(_items(), ReorderConfig(service_level=0.99))
    assert (hi["safety_stock"] >= lo["safety_stock"]).all()
    assert hi["safety_stock"].iloc[0] > lo["safety_stock"].iloc[0]


def test_sample_plan(sample_features: pd.DataFrame) -> None:  # noqa: F811
    r = reorder_plan(classify(sample_features))
    assert r["needs_reorder"].sum() > 0
    assert (r.loc[r["health"] == "Dead", "suggested_order_qty"] == 0).all()
    assert r["stockout_prob"].between(0, 1).all()


def test_expected_shortfall() -> None:
    from core.reorder import expected_shortfall

    # No stock: every unit demanded is short.
    assert expected_shortfall(0, 2.0, math.sqrt(2.0), 5) == pytest.approx(10.0)
    # Huge stock: nothing short; no demand: nothing short.
    assert expected_shortfall(1_000, 2.0, 2.0, 5) == pytest.approx(0.0, abs=1e-9)
    assert expected_shortfall(5, 0.0, 0.0, 5) == 0.0
    # Poisson check against a direct sum of (k - s) * P(k).
    mean, s = 6.0, 4
    k = np.arange(0, 200)
    direct = float(((k - s).clip(min=0) * stats.poisson.pmf(k, mean)).sum())
    assert expected_shortfall(s, mean / 3, math.sqrt(mean / 3), 3) == pytest.approx(direct)
    # Vectorised and decreasing in stock.
    out = expected_shortfall(np.arange(10), 1.0, 2.0, 7)
    assert out.shape == (10,) and np.all(np.diff(out) < 0)
