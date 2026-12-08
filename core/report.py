"""Report stage: the money headline numbers and summaries shown on the dashboard.

Every figure is a sum over the per-product decisions, so each one can be
traced to individual rows:

* **capital_blocked_dead**  - stock at cost in items classed Dead;
* **capital_blocked_slow**  - stock at cost in items classed Slow;
* **revenue_at_risk**       - expected unmet demand x price, summed over Reorder
  actions (lead time + target cover window);
* **recoverable_cash**      - expected cash from Discount and Liquidate actions
  (stated assumptions apply: elasticity, liquidation recovery);
* **cash_for_reorders**     - cost of all suggested Reorder quantities;
* **health_score** (0-100)  = 100 x (0.6 x share of stock value NOT in Dead/Slow
  items + 0.4 x share of revenue from items with < 50 % stock-out risk).
  It rewards capital in moving stock and good availability of what sells.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.actions import ACTIONS
from core.classification import HEALTH_ORDER

HEALTH_WEIGHT_STOCK = 0.6
HEALTH_WEIGHT_AVAILABILITY = 0.4
RISK_CUTOFF = 0.5


def health_score(decided: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """Inventory health score (0-100) and its two components."""
    value = decided["stock_value_cost"].astype(float)
    total_value = value.sum()
    stuck = decided["health"].astype(str).isin(["Dead", "Slow"])
    moving_share = 1 - value[stuck].sum() / total_value if total_value > 0 else 1.0
    rev = (
        decided["revenue_window"].astype(float)
        if "revenue_window" in decided
        else decided["revenue_total"].astype(float)
    )
    total_rev = rev.sum()
    risky = decided["stockout_prob"].astype(float) >= RISK_CUTOFF
    available_share = 1 - rev[risky].sum() / total_rev if total_rev > 0 else 1.0
    score = 100 * (
        HEALTH_WEIGHT_STOCK * moving_share + HEALTH_WEIGHT_AVAILABILITY * available_share
    )
    return float(round(score, 1)), {
        "moving_stock_share": float(moving_share),
        "available_revenue_share": float(available_share),
    }


def build_report(decided: pd.DataFrame, forecast_metrics: dict | None = None) -> dict[str, Any]:
    """Headline KPIs and summaries (JSON-serialisable) for the dashboard and run history."""
    health = decided["health"].astype(str)
    action = decided["action"]
    score, parts = health_score(decided)
    by_health = {
        h: {
            "items": int((health == h).sum()),
            "stock_value_cost": float(decided.loc[health == h, "stock_value_cost"].sum()),
        }
        for h in HEALTH_ORDER
    }
    by_action = {
        a: {
            "items": int((action == a).sum()),
            "impact_value": float(decided.loc[action == a, "impact_value"].sum()),
            "cash_needed": float(decided.loc[action == a, "cash_needed"].sum()),
        }
        for a in ACTIONS
    }
    recover = action.isin(["Discount", "Liquidate"])
    known = bool(decided["stock_known"].astype(bool).all()) if "stock_known" in decided else True
    report = {
        "as_of": str(pd.Timestamp(decided["as_of"].iloc[0]).date()) if "as_of" in decided else "",
        "items": int(len(decided)),
        "stock_value_cost": float(decided["stock_value_cost"].sum()),
        "capital_blocked_dead": by_health["Dead"]["stock_value_cost"],
        "capital_blocked_slow": by_health["Slow"]["stock_value_cost"],
        "revenue_at_risk": by_action["Reorder"]["impact_value"],
        "recoverable_cash": float(decided.loc[recover, "impact_value"].sum()),
        "cash_for_reorders": by_action["Reorder"]["cash_needed"],
        "items_at_risk": int((decided["stockout_prob"] >= RISK_CUTOFF).sum()),
        "health_score": score,
        "health_components": parts,
        "stock_known": known,
        "by_health": by_health,
        "by_action": by_action,
        "abc_counts": {k: int(v) for k, v in decided["abc"].value_counts().items()},
        "xyz_counts": {k: int(v) for k, v in decided["xyz"].value_counts().items()},
        "forecast": _jsonable(forecast_metrics or {}),
    }
    if not known:
        # Without a stock count these would be fabricated zeros; say "unknown" instead.
        for k in (
            "stock_value_cost",
            "capital_blocked_dead",
            "capital_blocked_slow",
            "revenue_at_risk",
            "recoverable_cash",
            "cash_for_reorders",
            "items_at_risk",
            "health_score",
            "health_components",
        ):
            report[k] = None
        for h in by_health.values():
            h["stock_value_cost"] = None
    return report


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/NaN so the report can be stored as JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
