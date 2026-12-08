"""Tests for the rule-based action engine (core.actions) and rupee formatting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from core.actions import ACTIONS, action_summary, decide_actions, plan_discount
from core.classification import classify
from core.config import ActionConfig, ReorderConfig
from core.features import weekly_series
from core.formatting import indian_group, inr
from core.reorder import reorder_plan
from core.seasonality import detect_seasonality
from tests.test_features import sample_features  # noqa: F401  (shared fixture)


def item(**kw) -> dict:
    """One product row with every column the engine reads; override what matters."""
    row = dict(
        sku="X",
        product_name="Item X",
        category="Apparel",
        unit_price=100.0,
        unit_cost=60.0,
        stock_on_hand=20.0,
        avg_daily_demand=1.0,
        daily_std=1.0,
        lead_time_days=7.0,
        health="Medium",
        health_reason="Sells 1.00 units/day.",
        never_sold=False,
        days_since_last_sale=1.0,
        days_since_first_sale=300.0,
        units_total=300.0,
        needs_reorder=False,
        suggested_order_qty=0.0,
        reorder_point=10.0,
        reorder_reason="Stock above the reorder point.",
        risk_text="Under 1% chance of stock-out",
        seasonal=False,
        trend_ratio=np.nan,
    )
    row.update(kw)
    row.setdefault(
        "days_of_cover",
        row["stock_on_hand"] / row["avg_daily_demand"] if row["avg_daily_demand"] > 0 else np.inf,
    )
    row["stock_value_cost"] = row["stock_on_hand"] * row["unit_cost"]
    row["order_value_cost"] = row["suggested_order_qty"] * row["unit_cost"]
    return row


def decide(*rows: dict, cfg: ActionConfig | None = None) -> pd.DataFrame:
    return decide_actions(pd.DataFrame(list(rows)), cfg).set_index("sku")


def season(**kw) -> dict:
    base = dict(
        seasonal=True,
        season_name="Holi",
        season_status="off_season",
        days_to_next_season=60.0,
        peak_units=50.0,
        recent_daily_rate=0.0,
        off_peak_daily_rate=0.1,
    )
    base.update(kw)
    return base


# ----------------------------------------------------------- basic rules ----


def test_reorder_when_below_reorder_point() -> None:
    d = decide(
        item(
            health="Fast",
            stock_on_hand=2,
            avg_daily_demand=4,
            daily_std=2,
            needs_reorder=True,
            suggested_order_qty=150,
        )
    )
    r = d.loc["X"]
    assert r["action"] == "Reorder" and r["action_label"] == "Reorder 150"
    assert r["order_qty"] == 150 and r["cash_needed"] == 150 * 60
    assert r["impact_type"] == "sales_at_risk" and r["impact_value"] > 0
    assert "Rs" in r["impact_text"]


def test_healthy_item_held() -> None:
    r = decide(item()).loc["X"]
    assert r["action"] == "Hold" and "Healthy" in r["reason"] and r["cash_needed"] == 0


def test_dead_without_stock_stop_buying() -> None:
    r = decide(
        item(health="Dead", stock_on_hand=0, avg_daily_demand=0, days_since_last_sale=120)
    ).loc["X"]
    assert r["action"] == "Stop buying"


def test_long_dead_liquidated_with_stated_recovery() -> None:
    r = decide(
        item(health="Dead", stock_on_hand=40, avg_daily_demand=0, days_since_last_sale=200)
    ).loc["X"]
    assert r["action"] == "Liquidate"
    assert r["impact_value"] == pytest.approx(40 * 60 * ActionConfig().liquidation_recovery)
    assert "200 days" in r["reason"]


def test_never_sold_liquidated() -> None:
    r = decide(
        item(
            health="Dead",
            never_sold=True,
            stock_on_hand=10,
            avg_daily_demand=0,
            days_since_last_sale=np.nan,
            units_total=0,
        )
    ).loc["X"]
    assert r["action"] == "Liquidate" and "No sale recorded" in r["reason"]


def test_recently_dead_discount_vs_liquidate_compares_cash() -> None:
    dead = item(
        health="Dead",
        stock_on_hand=30,
        avg_daily_demand=0,
        days_since_last_sale=100,
        units_total=600,
        days_since_first_sale=360,
        unit_price=200,
        unit_cost=100,
    )
    r = decide(dead).loc["X"]
    assert r["action"] == "Discount"
    assert 200 * (1 - r["discount_pct"]) >= 100  # dead floor: never below cost
    assert "liquidating now" in r["reason"]
    # A markdown that would move under 25 % of stock only delays liquidation.
    stale = {**dead, "units_total": 20}
    r2 = decide(stale).loc["X"]
    assert r2["action"] == "Liquidate" and "only delay" in r2["reason"]


def test_thin_margin_dead_item_liquidated() -> None:
    r = decide(
        item(
            health="Dead",
            stock_on_hand=30,
            avg_daily_demand=0,
            days_since_last_sale=100,
            unit_price=100,
            unit_cost=97,
        )
    ).loc["X"]
    assert r["action"] == "Liquidate" and "too thin" in r["reason"]


def test_slow_item_bundled_with_fast_seller() -> None:
    slow = item(
        sku="S",
        health="Slow",
        stock_on_hand=300,
        avg_daily_demand=1.0,
        health_reason="Stock lasts too long.",
    )
    fast = item(
        sku="F",
        product_name="Best Seller",
        health="Fast",
        unit_price=300,
        unit_cost=150,
        avg_daily_demand=8,
    )
    d = decide(slow, fast)
    assert d.loc["S", "action"] == "Bundle" and d.loc["S", "bundle_with"] == "F"
    assert "Best Seller" in d.loc["S", "reason"]


def test_slow_item_discount_keeps_margin_floor() -> None:
    cfg = ActionConfig()
    r = decide(item(health="Slow", stock_on_hand=300, avg_daily_demand=1.0)).loc["X"]
    assert r["action"] == "Discount"
    assert 100 * (1 - r["discount_pct"]) >= 60 * (1 + cfg.slow_margin_floor) - 1e-9


def test_slow_item_with_thin_margin_held() -> None:
    r = decide(item(health="Slow", stock_on_hand=300, unit_cost=95)).loc["X"]
    assert r["action"] == "Hold" and "too thin" in r["reason"]


def test_falling_trend_stop_buying() -> None:
    r = decide(item(trend_ratio=0.3, needs_reorder=True, suggested_order_qty=40)).loc["X"]
    assert r["action"] == "Stop buying" and "70%" in r["reason"]
    assert r["impact_value"] == 40 * 60


# ------------------------------------------------------------- seasonal ----


def test_off_season_close_is_held() -> None:
    r = decide(
        item(
            health="Dead",
            stock_on_hand=50,
            avg_daily_demand=0,
            days_since_last_sale=100,
            **season(days_to_next_season=60),
        )
    ).loc["X"]
    assert r["action"] == "Hold" and "Holi" in r["reason"]
    assert r["impact_type"] == "holding_saving"


def test_off_season_far_is_cleared() -> None:
    r = decide(
        item(
            health="Medium",
            stock_on_hand=50,
            avg_daily_demand=0.5,
            **season(days_to_next_season=340, recent_daily_rate=0.5),
        )
    ).loc["X"]
    assert r["action"] in ("Discount", "Liquidate")
    assert "season ended" in r["reason"]


def test_pre_season_reorders_to_last_season_peak() -> None:
    r = decide(
        item(
            stock_on_hand=10,
            **season(season_status="pre_season", days_to_next_season=20, peak_units=80),
        )
    ).loc["X"]
    assert r["action"] == "Reorder" and r["order_qty"] >= 70
    assert "80 units" in r["reason"]


def test_in_season_follows_reorder_point() -> None:
    r = decide(
        item(
            stock_on_hand=3,
            needs_reorder=True,
            suggested_order_qty=25,
            **season(season_status="in_season", season_name="Winter"),
        )
    ).loc["X"]
    assert r["action"] == "Reorder" and r["order_qty"] == 25 and "Winter" in r["reason"]


# ------------------------------------------------------ discount planner ----


def test_plan_discount_goals() -> None:
    row = pd.Series(item(stock_on_hand=100, avg_daily_demand=1.0))
    cfg = ActionConfig()
    p = plan_discount(row, 0.10, cfg)
    assert p is not None and p.goal == "margin"
    assert (
        p.pct == min(s for s in cfg.discount_steps if 1.0 * (1 - s) ** -2 * 60 >= 80)
        if p.clears_target
        else p.pct == p.max_pct
    )
    pc = plan_discount(row, 0.0, cfg, goal="cash")
    options = [
        plan_discount(row, 0.0, ActionConfig(discount_steps=(s,)), goal="cash")
        for s in cfg.discount_steps
        if 100 * (1 - s) >= 60
    ]
    assert pc.total_value == pytest.approx(max(o.total_value for o in options))


def test_higher_elasticity_sells_more() -> None:
    row = pd.Series(item(stock_on_hand=500, avg_daily_demand=1.0))
    lo = plan_discount(row, 0.0, ActionConfig(price_elasticity=1.0, discount_steps=(0.3,)))
    hi = plan_discount(row, 0.0, ActionConfig(price_elasticity=3.0, discount_steps=(0.3,)))
    assert hi.expected_units > lo.expected_units
    assert lo.expected_units == pytest.approx(1.0 * 0.7**-1 * 60)


# ------------------------------------------------------------ demo data ----


@pytest.fixture(scope="module")
def decided(sample_features: pd.DataFrame) -> pd.DataFrame:  # noqa: F811
    as_of = sample_features["as_of"].iloc[0]
    from core.cleaning import clean_sales
    from core.ingest import read_table
    from tests.test_features import DATA  # local import keeps fixture wiring obvious

    sales = clean_sales(
        read_table((DATA / "sample_sales.csv").read_bytes(), "s.csv").frame,
        today=pd.Timestamp("2026-12-01"),
    ).data
    sea = detect_seasonality(
        weekly_series(sales, as_of, 52, pd.Index(sample_features["sku"])), as_of
    )
    plan = reorder_plan(classify(sample_features), ReorderConfig())
    return decide_actions(plan.merge(sea, left_on="sku", right_index=True, how="left"))


def test_one_action_per_product(decided: pd.DataFrame) -> None:
    assert decided["sku"].is_unique and len(decided) == 150
    assert decided["action"].isin(ACTIONS).all()
    assert (decided["reason"].str.len() > 20).all()
    assert np.isfinite(decided["impact_value"]).all() and (decided["impact_value"] >= 0).all()


def test_demo_shows_every_action(decided: pd.DataFrame) -> None:
    # 'Check stock' only appears when no stock count was given (see test_pipeline).
    assert set(decided["action"]) == set(ACTIONS) - {"Check stock"}


def test_demo_decisions_are_consistent(decided: pd.DataFrame) -> None:
    assert (decided.loc[decided["action"] != "Reorder", "cash_needed"] == 0).all()
    disc = decided[decided["action"] == "Discount"]
    assert (disc["unit_price"] * (1 - disc["discount_pct"]) >= disc["unit_cost"] - 1e-6).all()
    # Nothing dead is reordered.
    assert not ((decided["health"].astype(str) == "Dead") & (decided["action"] == "Reorder")).any()
    summary = action_summary(decided)
    assert summary["items"].sum() == 150


# ------------------------------------------------------------ formatting ----


@pytest.mark.parametrize(
    "value,text",
    [
        (0, "Rs 0"),
        (999, "Rs 999"),
        (28500, "Rs 28,500"),
        (128500, "Rs 1,28,500"),
        (12345678, "Rs 1,23,45,678"),
        (-4500, "-Rs 4,500"),
        (1234.5, "Rs 1,235"),
    ],
)
def test_inr(value: float, text: str) -> None:
    assert inr(value) == text


def test_inr_edge_cases() -> None:
    assert inr(math.nan) == "Rs -" and inr(math.inf) == "Rs -"
    assert inr(1234.567, decimals=2) == "Rs 1,234.57"
    assert indian_group(100000) == "1,00,000"
