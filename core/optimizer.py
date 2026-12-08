"""Purchase optimizer: the best set of reorders when cash is limited.

Problem. The Reorder actions together may cost more than the owner can spend.
Given a budget B, choose for every Reorder item one order size out of
``levels`` (share of the suggested quantity, e.g. 0, 25, 50, 75, 100 %) to

    maximise   sum_i  value_i(q_i)
    subject to sum_i  cost_i(q_i) <= B

where cost_i(q) = q x unit cost and value_i(q) is the **expected gross profit
protected** over the item's horizon (lead time + cover days):

    value_i(q) = (ES(s) - ES(s + q)) x (price - cost)

with ES(x) = expected units demanded but not available when x units are on
hand (``core.reorder.expected_shortfall``; Poisson or negative binomial demand,
the same model as the stock-out risk). Value has diminishing returns in q, so
part-orders are often worth more per rupee than full ones.

Method. A multiple-choice knapsack solved exactly by dynamic programming over
the budget in steps of ``grid`` rupees. Each option's cost is rounded *up* to
the grid, so a chosen plan never exceeds the real budget; the only
approximation is that up to ``grid`` rupees per item may be left unused.
``brute_force`` enumerates every combination for small inputs and is used in
the tests to confirm the DP is optimal.

Baseline. ``greedy_full_orders`` is what an owner might do by hand: buy whole
suggested orders in order of sales at risk until the money runs out. The UI
shows both, so the gain from optimizing is measured, not claimed.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.reorder import expected_shortfall

DEFAULT_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class PurchasePlan:
    """Result of an optimisation (one row per candidate item in ``lines``)."""

    budget: float
    lines: pd.DataFrame  # sku, product_name, supplier, order_qty, cost, value, ...
    total_cost: float
    total_value: float
    full_cost: float  # cost of every suggested order in full
    full_value: float  # value of every suggested order in full

    @property
    def funded(self) -> pd.DataFrame:
        return self.lines[self.lines["order_qty"] > 0]


def candidate_options(
    decided: pd.DataFrame, horizon_extra_days: int = 30, levels: tuple[float, ...] = DEFAULT_LEVELS
) -> pd.DataFrame:
    """Order-size options for every Reorder item: one row per (item, level).

    Columns: sku, level, qty, cost, value (expected gross profit protected).
    """
    rows = []
    items = decided[(decided["action"] == "Reorder") & (decided["order_qty"] > 0)]
    for _, r in items.iterrows():
        full = float(r["order_qty"])
        unit_cost, margin = float(r["unit_cost"]), float(r["unit_price"] - r["unit_cost"])
        horizon = float(r["lead_time_days"]) + horizon_extra_days
        stock = float(r["stock_on_hand"])
        qtys = np.unique(np.ceil(np.array(levels) * full))
        short = expected_shortfall(stock + qtys, r["avg_daily_demand"], r["daily_std"], horizon)
        base = float(expected_shortfall(stock, r["avg_daily_demand"], r["daily_std"], horizon))
        for q, sh in zip(qtys, short):
            rows.append(
                {
                    "sku": r["sku"],
                    "level": q / full if full else 0.0,
                    "qty": float(q),
                    "cost": float(q) * unit_cost,
                    "value": max(base - float(sh), 0.0) * max(margin, 0.0),
                }
            )
    return pd.DataFrame(rows, columns=["sku", "level", "qty", "cost", "value"])


def _solve_dp(groups: list[pd.DataFrame], budget: float, grid: float) -> list[int]:
    """Exact multiple-choice knapsack on a rupee grid; returns the chosen row per group."""
    cap = int(np.floor(budget / grid + 1e-9))
    best = np.zeros(cap + 1)  # best value using at most b grid units
    choice = np.zeros((len(groups), cap + 1), dtype=np.int32)
    for g, opts in enumerate(groups):
        new = np.full(cap + 1, -np.inf)
        pick = np.zeros(cap + 1, dtype=np.int32)
        for j, (c, v) in enumerate(zip(opts["cost"], opts["value"])):
            w = int(np.ceil(c / grid - 1e-9))
            if w > cap:
                continue
            cand = np.full(cap + 1, -np.inf)
            cand[w:] = best[: cap + 1 - w] + v
            better = cand > new + 1e-12
            new[better], pick[better] = cand[better], j
        best, choice[g] = new, pick
    # Walk back from the full budget.
    picks, b = [0] * len(groups), cap
    for g in range(len(groups) - 1, -1, -1):
        j = int(choice[g, b])
        picks[g] = j
        b -= int(np.ceil(groups[g]["cost"].iloc[j] / grid - 1e-9))
    return picks


def optimize_purchases(
    decided: pd.DataFrame,
    budget: float,
    grid: float | None = None,
    horizon_extra_days: int = 30,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
) -> PurchasePlan:
    """Best order size per Reorder item within ``budget`` (see module docstring)."""
    if budget < 0:
        raise ValueError("Budget cannot be negative.")
    opts = candidate_options(decided, horizon_extra_days, levels)
    info = decided.set_index("sku")
    if opts.empty:
        empty = pd.DataFrame(
            columns=[
                "sku",
                "product_name",
                "supplier",
                "suggested_qty",
                "order_qty",
                "cost",
                "value",
            ]
        )
        return PurchasePlan(budget, empty, 0.0, 0.0, 0.0, 0.0)
    groups = [
        g.sort_values("qty").reset_index(drop=True) for _, g in opts.groupby("sku", sort=False)
    ]
    full_cost = float(sum(g["cost"].iloc[-1] for g in groups))
    full_value = float(sum(g["value"].iloc[-1] for g in groups))
    if grid is None:  # ~20,000 budget steps keeps the DP fast at any budget size
        grid = max(1.0, float(min(budget, full_cost)) / 20_000)
    picks = _solve_dp(groups, min(budget, full_cost + grid * len(groups)), grid)
    lines = []
    for g, j in zip(groups, picks):
        sku = g["sku"].iloc[0]
        lines.append(
            {
                "sku": sku,
                "product_name": info.loc[sku, "product_name"],
                "supplier": info.loc[sku, "supplier"],
                "suggested_qty": float(g["qty"].iloc[-1]),
                "order_qty": float(g["qty"].iloc[j]),
                "cost": float(g["cost"].iloc[j]),
                "value": float(g["value"].iloc[j]),
                "full_value": float(g["value"].iloc[-1]),
            }
        )
    lines_df = (
        pd.DataFrame(lines)
        .sort_values(["value", "cost"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return PurchasePlan(
        budget,
        lines_df,
        float(lines_df["cost"].sum()),
        float(lines_df["value"].sum()),
        full_cost,
        full_value,
    )


def greedy_full_orders(
    decided: pd.DataFrame, budget: float, horizon_extra_days: int = 30
) -> tuple[float, float]:
    """Hand-made baseline: whole orders by sales at risk until the budget runs out.

    Returns (cost, value) on the same value scale as the optimizer.
    """
    opts = candidate_options(decided, horizon_extra_days, (1.0,))
    if opts.empty:
        return 0.0, 0.0
    risk = decided.set_index("sku")["impact_value"]
    opts = opts.assign(risk=opts["sku"].map(risk)).sort_values("risk", ascending=False)
    spent = value = 0.0
    for c, v in zip(opts["cost"], opts["value"]):
        if spent + c <= budget + 1e-9:
            spent, value = spent + c, value + v
    return spent, value


def brute_force(options: pd.DataFrame, budget: float) -> tuple[float, list[float]]:
    """Exhaustive optimum for small inputs (tests only): (best value, qty per sku)."""
    groups = [g.reset_index(drop=True) for _, g in options.groupby("sku", sort=False)]
    best, best_q = 0.0, [0.0] * len(groups)
    for combo in itertools.product(*[range(len(g)) for g in groups]):
        cost = sum(g["cost"].iloc[j] for g, j in zip(groups, combo))
        if cost <= budget + 1e-9:
            val = sum(g["value"].iloc[j] for g, j in zip(groups, combo))
            if val > best + 1e-9:
                best, best_q = val, [float(g["qty"].iloc[j]) for g, j in zip(groups, combo)]
    return best, best_q
