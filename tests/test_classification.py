"""Tests for health, ABC and XYZ classification (core.classification)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.classification import abc_class, class_summary, classify, health_class, xyz_class
from core.config import ClassificationConfig
from tests.test_features import sample_features  # noqa: F401  (shared fixture)

# ------------------------------------------------------------------ ABC ----


def test_abc_textbook_example() -> None:
    rev = pd.Series([50, 30, 10, 5, 3, 2], index=list("abcdef"), dtype=float)
    # Share reached before each item: 0, .50, .80, .90, .95, .98
    assert abc_class(rev).tolist() == ["A", "A", "B", "B", "C", "C"]


def test_abc_order_independent_and_index_kept() -> None:
    rev = pd.Series([2, 50, 5, 30, 3, 10], index=list("fadbec"), dtype=float)
    assert abc_class(rev).to_dict() == {"f": "C", "a": "A", "d": "B", "b": "A", "e": "C", "c": "B"}


def test_abc_dominant_item_is_a_and_zero_revenue_is_c() -> None:
    rev = pd.Series([1000, 1, 0], index=["big", "small", "none"], dtype=float)
    out = abc_class(rev)
    assert out["big"] == "A" and out["none"] == "C"


def test_abc_all_zero_and_bad_cuts() -> None:
    assert set(abc_class(pd.Series([0.0, 0.0]))) == {"C"}
    with pytest.raises(ValueError):
        abc_class(pd.Series([1.0]), a_cut=0.9, b_cut=0.8)


def test_abc_a_share_is_about_80_percent() -> None:
    rng = np.random.default_rng(1)
    rev = pd.Series(rng.pareto(1.5, 500) * 1000)
    cls = abc_class(rev)
    a_share = rev[cls == "A"].sum() / rev.sum()
    assert 0.80 <= a_share < 0.80 + rev.max() / rev.sum() + 1e-9


# ------------------------------------------------------------------ XYZ ----


def test_xyz_cuts_and_unknown() -> None:
    cv = pd.Series([0.2, 0.5, 0.7, 1.0, 1.5, np.nan])
    assert xyz_class(cv).tolist() == ["X", "X", "Y", "Y", "Z", "Z"]
    assert xyz_class(cv, 0.3, 0.6).tolist() == ["X", "Y", "Z", "Z", "Z", "Z"]
    with pytest.raises(ValueError):
        xyz_class(cv, 1.0, 0.5)


# --------------------------------------------------------------- health ----


def _feat() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sku": ["never", "old", "quiet", "overstock", "f1", "f2", "m1", "m2", "m3", "m4"],
            "never_sold": [True] + [False] * 9,
            "days_since_last_sale": [np.nan, 100, 50, 1, 0, 0, 2, 3, 4, 5],
            "days_of_cover": [np.inf, np.inf, 300, 400, 10, 12, 30, 40, 50, 60],
            "avg_daily_demand": [0, 0, 0.1, 0.5, 9, 8, 1, 1.5, 0.8, 0.6],
        }
    ).set_index("sku")


def test_health_rules_in_order() -> None:
    h, reason = health_class(_feat(), ClassificationConfig(fast_top_share=0.34))
    assert h.to_dict() == {
        "never": "Dead",
        "old": "Dead",
        "quiet": "Slow",
        "overstock": "Slow",
        "f1": "Fast",
        "f2": "Fast",
        "m1": "Medium",
        "m2": "Medium",
        "m3": "Medium",
        "m4": "Medium",
    }
    assert "100 days" in reason["old"] and "No sale recorded" in reason["never"]
    assert "400 days" in reason["overstock"] and "top" in reason["f1"]
    assert all(reason.str.len() > 0)


def test_health_thresholds_are_configurable() -> None:
    cfg = ClassificationConfig(dead_after_days=40, slow_cover_days=500, fast_top_share=0.2)
    h, _ = health_class(_feat(), cfg)
    assert h["quiet"] == "Dead"  # 50 days >= 40
    assert h["overstock"] != "Slow"  # 400 days of cover < 500
    assert (h == "Fast").sum() == round(0.2 * 7)  # 7 active items


def test_at_least_one_fast_when_items_sell() -> None:
    f = _feat().loc[["m1"]]
    h, _ = health_class(f, ClassificationConfig(fast_top_share=0.01))
    assert h["m1"] == "Fast"


def test_classify_adds_columns(sample_features: pd.DataFrame) -> None:  # noqa: F811
    c = classify(sample_features)
    for col in (
        "health",
        "abc",
        "xyz",
        "health_reason",
        "abc_reason",
        "xyz_reason",
        "revenue_share",
    ):
        assert col in c.columns
    assert set(c["health"].astype(str)) == {"Fast", "Medium", "Slow", "Dead"}
    assert c["revenue_share"].sum() == pytest.approx(1.0)
    # The demo data has dead stock holding real money.
    dead = c[c["health"] == "Dead"]
    assert len(dead) >= 5 and dead["stock_value_cost"].sum() > 0
    summary = class_summary(c)
    assert sum(v["items"] for v in summary.values()) == len(c)


def test_classify_single_product() -> None:
    f = pd.DataFrame(
        {
            "sku": ["A"],
            "never_sold": [False],
            "days_since_last_sale": [0.0],
            "days_of_cover": [5.0],
            "avg_daily_demand": [2.0],
            "revenue_total": [500.0],
            "weekly_cv": [np.nan],
            "stock_value_cost": [100.0],
        }
    )
    c = classify(f)
    assert c.loc[0, "health"] == "Fast" and c.loc[0, "abc"] == "A" and c.loc[0, "xyz"] == "Z"
