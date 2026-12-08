"""Classify stage: health, ABC and XYZ class for every product, with reasons.

* **Health** (Fast / Medium / Slow / Dead) answers "is this item moving?":
    1. Dead   - never sold, or no sale for ``dead_after_days``;
    2. Slow   - no sale for ``slow_after_days``, or stock lasts longer than
                ``slow_cover_days`` at the current speed;
    3. Fast   - among the remaining items, the top ``fast_top_share`` by
                average units per day;
    4. Medium - everything else.
* **ABC** answers "how much money does it bring?": items sorted by revenue;
  A until cumulative revenue reaches ``abc_a_cut`` (80 %), B until
  ``abc_b_cut`` (95 %), C after. The item that crosses a boundary belongs to
  the class it starts in, so a single dominant item is always A.
* **XYZ** answers "how predictable is it?": coefficient of variation of
  weekly units; X <= 0.5 < Y <= 1.0 < Z. Too little history or no sales -> Z.

Every class comes with a one-line reason so the owner can check it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import ClassificationConfig

HEALTH_ORDER = ["Fast", "Medium", "Slow", "Dead"]


def abc_class(revenue: pd.Series, a_cut: float = 0.80, b_cut: float = 0.95) -> pd.Series:
    """ABC class from revenue (index preserved). Zero-revenue items are C."""
    if not 0 < a_cut < b_cut <= 1:
        raise ValueError("ABC cuts must satisfy 0 < A < B <= 1.")
    rev = revenue.astype(float).clip(lower=0).fillna(0.0)
    total = rev.sum()
    out = pd.Series("C", index=rev.index, dtype=object)
    if total <= 0:
        return out
    order = rev.sort_values(ascending=False, kind="mergesort")
    share_before = (order.cumsum() - order) / total  # share reached before this item
    cls = np.where(share_before < a_cut, "A", np.where(share_before < b_cut, "B", "C"))
    cls = np.where(order.to_numpy() > 0, cls, "C")
    out.loc[order.index] = cls
    return out


def xyz_class(cv: pd.Series, x_cut: float = 0.50, y_cut: float = 1.00) -> pd.Series:
    """XYZ class from weekly coefficient of variation; NaN (unknown) -> Z."""
    if not 0 < x_cut < y_cut:
        raise ValueError("XYZ cuts must satisfy 0 < X < Y.")
    c = cv.astype(float)
    return pd.Series(
        np.where(c <= x_cut, "X", np.where(c <= y_cut, "Y", "Z")), index=cv.index, dtype=object
    )


def health_class(feat: pd.DataFrame, cfg: ClassificationConfig) -> tuple[pd.Series, pd.Series]:
    """Health class and its reason for each row of a features table."""
    days = feat["days_since_last_sale"].astype(float)
    cover = feat["days_of_cover"].astype(float)
    speed = feat["avg_daily_demand"].astype(float)
    never = feat["never_sold"].astype(bool)

    dead = never | (days >= cfg.dead_after_days)
    slow_recency = ~dead & (days >= cfg.slow_after_days)
    slow_cover = ~dead & ~slow_recency & (cover > cfg.slow_cover_days)
    active = ~dead & ~slow_recency & ~slow_cover & (speed > 0)
    # Fast = top share of active items by speed (at least one item if any are active).
    fast = pd.Series(False, index=feat.index)
    if active.any():
        n_fast = max(1, int(round(cfg.fast_top_share * active.sum())))
        top = speed[active].sort_values(ascending=False, kind="mergesort").index[:n_fast]
        fast.loc[top] = True

    health = pd.Series("Medium", index=feat.index, dtype=object)
    health[fast] = "Fast"
    health[slow_recency | slow_cover] = "Slow"
    health[dead] = "Dead"

    reason = pd.Series("", index=feat.index, dtype=object)
    for i in feat.index:
        if never[i]:
            reason[i] = "No sale recorded in the data."
        elif dead[i]:
            reason[i] = f"No sale in {int(days[i])} days (Dead after {cfg.dead_after_days})."
        elif slow_recency[i]:
            reason[i] = f"No sale in {int(days[i])} days (Slow after {cfg.slow_after_days})."
        elif slow_cover[i]:
            cv_txt = (
                "never runs out at current speed"
                if not np.isfinite(cover[i])
                else f"{cover[i]:,.0f} days of stock"
            )
            reason[i] = f"Stock lasts too long: {cv_txt} (Slow above {cfg.slow_cover_days:,.0f})."
        elif fast[i]:
            reason[i] = (
                f"Sells {speed[i]:.1f} units/day, in the top "
                f"{cfg.fast_top_share:.0%} of active items."
            )
        else:
            reason[i] = f"Sells {speed[i]:.2f} units/day, last sale {int(days[i])} day(s) ago."
    return health, reason


def classify(feat: pd.DataFrame, cfg: ClassificationConfig | None = None) -> pd.DataFrame:
    """Add ``health``, ``abc``, ``xyz`` and reason columns to a features table.

    ABC uses revenue over the full history in the file (``revenue_total``).
    """
    cfg = cfg or ClassificationConfig()
    out = feat.copy()
    out["health"], out["health_reason"] = health_class(out, cfg)
    out["abc"] = abc_class(out["revenue_total"], cfg.abc_a_cut, cfg.abc_b_cut)
    out["xyz"] = xyz_class(out["weekly_cv"], cfg.xyz_x_cut, cfg.xyz_y_cut)
    total = out["revenue_total"].sum()
    share = out["revenue_total"] / total if total > 0 else out["revenue_total"] * 0
    out["revenue_share"] = share
    out["abc_reason"] = [f"{s:.1%} of total revenue." for s in share]
    out["xyz_reason"] = [
        "Not enough sales history to judge."
        if not np.isfinite(c)
        else f"Weekly sales vary by {c:.0%} of their average."
        for c in out["weekly_cv"]
    ]
    out["health"] = pd.Categorical(out["health"], categories=HEALTH_ORDER, ordered=True)
    return out


def class_summary(classified: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Counts and stock value (at cost) per health class, for the dashboard."""
    g = classified.groupby("health", observed=False)
    return {
        str(k): {"items": int(len(v)), "stock_value_cost": float(v["stock_value_cost"].sum())}
        for k, v in g
    }
