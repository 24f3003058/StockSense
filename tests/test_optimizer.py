"""Tests for the budget purchase optimizer (core.optimizer)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.optimizer import (
    _solve_dp,
    brute_force,
    candidate_options,
    greedy_full_orders,
    optimize_purchases,
)
from core.pipeline import clear_cache, load_demo_inputs, run_pipeline

TODAY = pd.Timestamp("2026-12-01")


@pytest.fixture(scope="module")
def decided() -> pd.DataFrame:
    clear_cache()
    sales, stock = load_demo_inputs()
    r = run_pipeline(sales, stock, today=TODAY)
    return r.outputs["decided"]


def _random_options(rng: np.random.Generator, n_items: int) -> pd.DataFrame:
    """Integer costs, concave values with diminishing returns, like real options."""
    rows = []
    for i in range(n_items):
        unit = int(rng.integers(5, 40))
        full = int(rng.integers(2, 12))
        scale = float(rng.uniform(10, 200))
        for q in sorted({0, full // 4, full // 2, (3 * full) // 4, full}):
            rows.append(
                {
                    "sku": f"S{i}",
                    "level": q / full,
                    "qty": float(q),
                    "cost": float(q * unit),
                    "value": scale * (1 - np.exp(-q / full * 2)),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", range(25))
def test_dp_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    opts = _random_options(rng, n_items=int(rng.integers(1, 6)))
    budget = float(rng.integers(0, int(opts.groupby("sku")["cost"].max().sum()) + 20))
    groups = [g.reset_index(drop=True) for _, g in opts.groupby("sku", sort=False)]
    picks = _solve_dp(groups, budget, grid=1.0)
    dp_cost = sum(g["cost"].iloc[j] for g, j in zip(groups, picks))
    dp_value = sum(g["value"].iloc[j] for g, j in zip(groups, picks))
    best, _ = brute_force(opts, budget)
    assert dp_cost <= budget + 1e-9
    assert dp_value == pytest.approx(best, rel=1e-9, abs=1e-9)


def test_options_have_diminishing_returns(decided: pd.DataFrame) -> None:
    opts = candidate_options(decided)
    n_reorder = int(((decided["action"] == "Reorder") & (decided["order_qty"] > 0)).sum())
    assert opts["sku"].nunique() == n_reorder > 0
    for _, g in opts.groupby("sku"):
        g = g.sort_values("qty")
        assert g["qty"].iloc[0] == 0 and g["value"].iloc[0] == 0
        assert (np.diff(g["value"]) >= -1e-9).all()  # more stock never protects less
        per_unit = np.diff(g["value"]) / np.maximum(np.diff(g["qty"]), 1)
        assert (np.diff(per_unit) <= 1e-6).all()  # each extra unit protects no more


def test_budget_respected_and_beats_greedy(decided: pd.DataFrame) -> None:
    full = optimize_purchases(decided, 1e12)
    for share in (0.1, 0.25, 0.5):
        budget = full.full_cost * share
        plan = optimize_purchases(decided, budget)
        assert plan.total_cost <= budget + 1e-6
        _, greedy_value = greedy_full_orders(decided, budget)
        assert plan.total_value >= greedy_value - 1e-6
    assert full.total_value == pytest.approx(full.full_value)
    assert full.total_cost == pytest.approx(full.full_cost)


def test_zero_budget_and_no_candidates(decided: pd.DataFrame) -> None:
    plan = optimize_purchases(decided, 0)
    assert plan.total_cost == 0 and plan.funded.empty
    none = optimize_purchases(decided[decided["action"] != "Reorder"], 50_000)
    assert none.lines.empty and none.total_value == 0
    with pytest.raises(ValueError):
        optimize_purchases(decided, -1)


def test_large_budget_grid_is_fast(decided: pd.DataFrame) -> None:
    import time

    t = time.perf_counter()
    optimize_purchases(decided, 1e9)
    optimize_purchases(decided, 1e5)
    assert time.perf_counter() - t < 10
