"""Decide stage: exactly one action per product, with a reason and a rupee impact.

The engine is a fixed, ordered list of rules. The first rule that applies
decides; nothing is learned or hidden. Rules, in order:

1. **Seasonal items** (see :mod:`core.seasonality`)
   * in or just before the season: *Reorder* if stock is short of what is
     needed (the reorder point now, or last season's peak sales before the
     season), else *Hold*;
   * off-season with stock: *Hold* for next season when holding is cheaper
     than marking down (holding cost = stock at cost x yearly holding rate x
     days to next season / 365) and the season is close enough, else *Discount*
     (priced on the last 2 weeks' speed, or a share of last year's off-peak
     speed if nothing sold lately);
   * off-season without stock: *Hold* (buy again shortly before the season).
2. **Dead items** (never sold, or no sale for ``dead_after_days``)
   * no stock: *Stop buying*;
   * unsold for ``liquidate_after_days`` or never sold: *Liquidate*;
   * otherwise *Discount* (down to cost) when it is expected to clear at least
     ``min_clearance_share`` of the stock in the window and its expected cash -
     window sales plus liquidating what is left, minus holding costs - beats
     liquidating now; else *Liquidate*.
3. **Falling demand** (last 13 weeks at or below half of the 13 before):
   *Stop buying* and sell down what is left.
4. **Slow items**: no stock -> *Hold* (do not restock); a fast seller to pair
   with -> *Bundle* (each fast seller anchors one bundle, same category
   preferred, items with the most capital tied up choose first); else *Discount*
   keeping ``slow_margin_floor`` margin;
   if no discount keeps that margin -> *Hold*.
5. **Due for reorder** (stock at or below the reorder point): *Reorder*.
6. Everything else: *Hold*.

Discount size: for slow items, the smallest step whose expected sales in the
clearance window reach the target sell-through; for dead and off-season
items, the step with the most expected cash. Never below the margin floor. Expected
sales use a stated price-elasticity assumption (see :class:`ActionConfig`).
Rupee impacts are computed, never typed in, and labelled with their basis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from core.config import ActionConfig, ReorderConfig
from core.formatting import inr
from core.reorder import expected_shortfall

ACTIONS = ("Reorder", "Hold", "Discount", "Bundle", "Liquidate", "Stop buying", "Check stock")

#: What each impact figure means. Different types are never added together.
IMPACT_LABELS = {
    "sales_at_risk": "Sales at risk",
    "cash_recovery": "Expected cash back",
    "capital_tied": "Capital tied up",
    "holding_saving": "Saved vs markdown",
    "purchase_avoided": "Purchase avoided",
    "none": "-",
}
#: Impact types that are money gained or protected, used to rank "do these first".
PRIORITY_IMPACTS = ("sales_at_risk", "cash_recovery")


@dataclass
class Decision:
    """One product's decision."""

    action: str
    reason: str
    impact_type: str = "none"  # one of IMPACT_LABELS
    impact_value: float = 0.0
    impact_text: str = ""
    discount_pct: float = 0.0
    order_qty: float = 0.0
    cash_needed: float = 0.0
    bundle_with: str = ""

    @property
    def label(self) -> str:
        if self.action == "Discount":
            return f"Discount {self.discount_pct:.0%}"
        if self.action == "Reorder":
            return f"Reorder {self.order_qty:,.0f}"
        return self.action


@dataclass
class DiscountPlan:
    pct: float
    expected_units: float
    expected_cash: float
    max_pct: float
    clears_target: bool
    leftover_value: float = 0.0  # liquidation value of units unsold after the window
    goal: str = "margin"
    holding_cost: float = 0.0  # cost of keeping unsold stock through the window

    @property
    def total_value(self) -> float:
        return self.expected_cash + self.leftover_value - self.holding_cost


def plan_discount(
    row: pd.Series,
    floor: float,
    cfg: ActionConfig,
    speed: float | None = None,
    goal: str = "margin",
    holding_rate: float = 0.0,
) -> DiscountPlan | None:
    """Choose a discount step, never pricing below ``cost x (1 + floor)``.

    goal="margin" (slow items): the smallest step expected to sell
    ``target_sell_through`` of stock within the clearance window, else the
    largest allowed step.
    goal="cash" (dead or off-season items): the step with the most expected
    cash, counting units still unsold after the window at liquidation value,
    minus the holding cost of the average stock carried through the window.

    ``speed`` is the undiscounted units/day to start from (default: the item's
    recent average; if that is 0, a share of its long-run average).
    Returns ``None`` when even the first step would break the margin floor.
    """
    price, cost, stock = (
        float(row["unit_price"]),
        float(row["unit_cost"]),
        float(row["stock_on_hand"]),
    )
    if price <= 0 or stock <= 0:
        return None
    speed = float(row["avg_daily_demand"]) if speed is None else float(speed)
    if speed <= 0:
        age = max(float(row.get("days_since_first_sale", 0) or 0) + 1, 1.0)
        speed = float(row.get("units_total", 0) or 0) / age * cfg.revival_share
    allowed = [
        s for s in sorted(cfg.discount_steps) if price * (1 - s) >= cost * (1 + floor) - 1e-9
    ]
    if not allowed:
        return None
    plans = []
    for s in allowed:
        lift = (1 - s) ** (-cfg.price_elasticity)
        units = min(stock, speed * lift * cfg.clearance_window_days)
        carried = (stock - units / 2) * cost * holding_rate * cfg.clearance_window_days / 365
        plans.append(
            DiscountPlan(
                s,
                units,
                units * price * (1 - s),
                allowed[-1],
                units >= cfg.target_sell_through * stock - 1e-9,
                (stock - units) * cost * cfg.liquidation_recovery if goal == "cash" else 0.0,
                goal,
                carried if goal == "cash" else 0.0,
            )
        )
    if goal == "cash":
        return max(plans, key=lambda p: (p.total_value, -p.pct))
    return next((p for p in plans if p.clears_target), plans[-1])


def _fast_partners(df: pd.DataFrame) -> pd.DataFrame:
    fast = df[df["health"].astype(str) == "Fast"]
    return fast.sort_values("avg_daily_demand", ascending=False)


def _find_partner(row: pd.Series, partners: pd.DataFrame, cfg: ActionConfig) -> pd.Series | None:
    ok = partners[
        (partners["sku"] != row["sku"])
        & (partners["unit_price"] * cfg.bundle_price_ratio >= row["unit_price"])
    ]
    if ok.empty:
        return None
    same = ok[ok["category"] == row["category"]]
    return (same if len(same) else ok).iloc[0]


# ----------------------------------------------------------------- rules ----


def _reorder(row: pd.Series, qty: float, rcfg: ReorderConfig, why: str) -> Decision:
    price, cost = float(row["unit_price"]), float(row["unit_cost"])
    horizon = float(row["lead_time_days"]) + rcfg.target_cover_days
    short = float(
        expected_shortfall(row["stock_on_hand"], row["avg_daily_demand"], row["daily_std"], horizon)
    )
    if row.get("_season_short", 0) > short:
        short = float(row["_season_short"])
    at_risk = short * price
    return Decision(
        action="Reorder",
        order_qty=qty,
        cash_needed=qty * cost,
        reason=why,
        impact_type="sales_at_risk",
        impact_value=at_risk,
        impact_text=(
            f"Without this order about {short:,.0f} unit(s) of demand may go unmet in "
            f"the next {horizon:.0f} days: {inr(at_risk)} of sales, "
            f"{inr(short * (price - cost))} of profit. Order costs {inr(qty * cost)}."
        ),
    )


def _discount(row: pd.Series, plan: DiscountPlan, why: str, cfg: ActionConfig) -> Decision:
    stock = float(row["stock_on_hand"])
    price = float(row["unit_price"])
    if plan.goal == "cash":
        target = " (the step with the most expected cash)"
    elif not plan.clears_target:
        target = " (largest discount the margin floor allows)"
    else:
        target = f" (smallest step expected to sell {cfg.target_sell_through:.0%} of stock)"
    return Decision(
        action="Discount",
        discount_pct=plan.pct,
        reason=(
            f"{why} Margin allows up to {plan.max_pct:.0%} off; "
            f"{plan.pct:.0%} off{target} brings the price to {inr(price * (1 - plan.pct))}."
        ),
        impact_type="cash_recovery",
        impact_value=plan.total_value,
        impact_text=(
            f"Expected to sell about {plan.expected_units:,.0f} of {stock:,.0f} units in "
            f"{cfg.clearance_window_days} days, recovering {inr(plan.expected_cash)}"
            + (
                f", then {inr(plan.leftover_value)} by liquidating the rest"
                if plan.leftover_value > 0
                else ""
            )
            + f" (assumes price elasticity {cfg.price_elasticity:g}). "
            f"{inr(row['stock_value_cost'])} is tied up at cost."
        ),
    )


def _liquidate(row: pd.Series, why: str, cfg: ActionConfig) -> Decision:
    value = float(row["stock_value_cost"])
    cash = value * cfg.liquidation_recovery
    return Decision(
        action="Liquidate",
        reason=f"{why} Sell the lot in bulk or at clearance and stop reordering.",
        impact_type="cash_recovery",
        impact_value=cash,
        impact_text=(
            f"Frees {inr(value)} of capital at cost; at about "
            f"{cfg.liquidation_recovery:.0%} of cost (assumption) that is "
            f"{inr(cash)} cash back, a loss of {inr(value - cash)} versus cost."
        ),
    )


def _seasonal(row: pd.Series, cfg: ActionConfig, rcfg: ReorderConfig) -> Decision:
    stock = float(row["stock_on_hand"])
    name = row["season_name"]
    days = float(row["days_to_next_season"])
    status = row["season_status"]
    if status in ("in_season", "pre_season"):
        need_qty = 0.0
        if status == "pre_season":
            need = float(row["peak_units"])
            if stock < need:
                need_qty = float(np.ceil(need - stock))
                row = row.copy()
                row["_season_short"] = need - stock
            why = (
                f"{name} season starts in about {days:.0f} days. Last season sold "
                f"{row['peak_units']:,.0f} units in its peak weeks; stock is {stock:,.0f}."
            )
        else:
            why = f"{name} season is on now. {row['reorder_reason']}"
        qty = max(need_qty, float(row["suggested_order_qty"]))
        if qty > 0:
            return _reorder(row, qty, rcfg, why)
        return Decision("Hold", f"{why} Stock is enough for now.")
    # Off-season
    if stock <= 0:
        return Decision(
            "Hold",
            (
                f"{name} item, off-season. Next season in about {days:.0f} days; "
                "buy again shortly before it, not now."
            ),
        )
    speed = float(row.get("recent_daily_rate") or 0)
    if speed <= 0:  # nothing sold lately: assume a share of last year's off-peak speed
        speed = float(row.get("off_peak_daily_rate") or 0) * cfg.revival_share
    plan = plan_discount(
        row,
        cfg.dead_margin_floor,
        cfg,
        speed=speed,
        goal="cash",
        holding_rate=rcfg.holding_cost_rate,
    )
    hold_cost = float(row["stock_value_cost"]) * rcfg.holding_cost_rate * days / 365
    if plan is not None:
        markdown_loss = stock * float(row["unit_price"]) * plan.pct
    else:
        markdown_loss = np.inf
    if days <= cfg.max_season_hold_days and hold_cost <= markdown_loss:
        md = (
            "no discount is possible above cost"
            if plan is None
            else f"a {plan.pct:.0%} markdown would give away up to {inr(markdown_loss)}"
        )
        return Decision(
            "Hold",
            (
                f"{name} season is over; the next starts in about {days:.0f} days. Keep the "
                f"{stock:,.0f} units: holding them costs about {inr(hold_cost)}, while {md}. "
                "Do not reorder until then."
            ),
            impact_type="holding_saving",
            impact_value=(markdown_loss - hold_cost) if np.isfinite(markdown_loss) else 0.0,
            impact_text=(
                f"Holding cost {inr(hold_cost)} ({rcfg.holding_cost_rate:.0%} a year of "
                f"{inr(row['stock_value_cost'])} at cost) until next season."
            ),
        )
    why = (
        f"{name} season ended and the next is {days:.0f} days away; {stock:,.0f} units "
        f"in stock, last sale {row['days_since_last_sale']:.0f} days ago."
    )
    return _discount_or_liquidate(row, plan, why, cfg)


def _discount_or_liquidate(
    row: pd.Series, plan: DiscountPlan | None, why: str, cfg: ActionConfig
) -> Decision:
    """Discount only if it clears enough stock and beats liquidating now on cash."""
    liq_now = float(row["stock_value_cost"]) * cfg.liquidation_recovery
    stock = float(row["stock_on_hand"])
    if plan is None:
        return _liquidate(row, why + " Margin too thin to discount.", cfg)
    if plan.expected_units < cfg.min_clearance_share * stock:
        return _liquidate(
            row,
            (
                f"{why} Even {plan.pct:.0%} off is expected to sell only about "
                f"{plan.expected_units:,.0f} in {cfg.clearance_window_days} days "
                f"(under {cfg.min_clearance_share:.0%} of stock), so a markdown "
                "would only delay clearing it."
            ),
            cfg,
        )
    if plan.total_value <= liq_now:
        return _liquidate(
            row,
            (
                f"{why} A {plan.pct:.0%} markdown is expected to bring "
                f"{inr(plan.total_value)} in all after holding costs, less than "
                f"{inr(liq_now)} from selling the lot now."
            ),
            cfg,
        )
    return _discount(
        row,
        plan,
        why + (f" Expected {inr(plan.total_value)} in all, versus {inr(liq_now)} liquidating now."),
        cfg,
    )


def decide_one(
    row: pd.Series, partners: pd.DataFrame, cfg: ActionConfig, rcfg: ReorderConfig
) -> Decision:
    """Apply the ordered rules to one product (see module docstring)."""
    if not bool(row.get("stock_known", True)):
        return _unknown_stock(row, cfg)
    stock = float(row["stock_on_hand"])
    health = str(row["health"])
    days = row["days_since_last_sale"]

    if bool(row.get("seasonal", False)):
        return _seasonal(row, cfg, rcfg)

    if health == "Dead":
        if bool(row["never_sold"]):
            why = "No sale recorded in the data."
        else:
            why = f"No sale in {days:.0f} days."
        if stock <= 0:
            return Decision("Stop buying", f"{why} No stock left; do not reorder.")
        why += f" {stock:,.0f} units in stock."
        if bool(row["never_sold"]) or days >= cfg.liquidate_after_days:
            return _liquidate(row, why, cfg)
        plan = plan_discount(
            row, cfg.dead_margin_floor, cfg, goal="cash", holding_rate=rcfg.holding_cost_rate
        )
        return _discount_or_liquidate(row, plan, why, cfg)

    trend = row.get("trend_ratio", np.nan)
    if pd.notna(trend) and trend <= cfg.stop_trend_ratio:
        avoided = float(row["order_value_cost"])
        return Decision(
            "Stop buying",
            (
                f"Sales fell {1 - trend:.0%} (last 13 weeks vs the 13 before). Sell the "
                f"{stock:,.0f} units left (about {row['days_of_cover']:.0f} days) "
                "and do not reorder."
                if stock > 0
                else f"Sales fell {1 - trend:.0%} (last 13 weeks vs the 13 before); do not reorder."
            ),
            impact_type="purchase_avoided" if avoided > 0 else "none",
            impact_value=avoided,
            impact_text=(
                f"Avoids a {inr(avoided)} purchase the reorder formula would have made."
                if avoided > 0
                else ""
            ),
        )

    if health == "Slow":
        if stock <= 0:
            return Decision("Hold", f"{row['health_reason']} No stock; restock only on demand.")
        partner = _find_partner(row, partners, cfg)
        if partner is not None:
            pair = (float(row["unit_price"]) + float(partner["unit_price"])) * (
                1 - cfg.bundle_discount
            )
            cost_pair = float(row["unit_cost"]) + float(partner["unit_cost"])
            if pair >= cost_pair * (1 + cfg.slow_margin_floor):
                return Decision(
                    "Bundle",
                    (
                        f"{row['health_reason']} Pair it with fast seller "
                        f"'{partner['product_name']}' "
                        f"({partner['avg_daily_demand']:.1f}/day) at {inr(pair)} for both "
                        f"({cfg.bundle_discount:.0%} off the pair), still above cost plus "
                        f"{cfg.slow_margin_floor:.0%}."
                    ),
                    impact_type="capital_tied",
                    impact_value=float(row["stock_value_cost"]),
                    impact_text=(
                        f"{inr(row['stock_value_cost'])} is tied up at cost; the bundle "
                        "moves it without a shop-wide discount."
                    ),
                    bundle_with=str(partner["sku"]),
                )
        plan = plan_discount(row, cfg.slow_margin_floor, cfg)
        if plan is None:
            return Decision(
                "Hold", f"{row['health_reason']} Margin too thin to discount; do not reorder."
            )
        return _discount(row, plan, row["health_reason"], cfg)

    if bool(row["needs_reorder"]):
        return _reorder(
            row,
            float(row["suggested_order_qty"]),
            rcfg,
            f"{row['risk_text']}. {row['reorder_reason']}",
        )

    if np.isfinite(row["days_of_cover"]):
        cover = f"{row['days_of_cover']:.0f} days of stock"
    else:
        cover = "stock with no recent sales"
    return Decision(
        "Hold",
        f"Healthy: {cover}, above the reorder point "
        f"{row['reorder_point']:,.1f}. {row['risk_text']}.",
    )


def _unknown_stock(row: pd.Series, cfg: ActionConfig) -> Decision:
    """Decisions that need no stock count. Anything that does (reorder quantity,
    discount, bundle, liquidation) becomes 'Check stock' with the target level."""
    health = str(row["health"])
    if health == "Dead":
        why = (
            "No sale recorded in the data."
            if bool(row["never_sold"])
            else f"No sale in {row['days_since_last_sale']:.0f} days."
        )
        return Decision(
            "Stop buying",
            f"{why} Do not reorder. Stock level not provided: count "
            "what is left; with a stock list StockSense can plan a "
            "discount or clearance.",
        )
    trend = row.get("trend_ratio", np.nan)
    if pd.notna(trend) and trend <= cfg.stop_trend_ratio:
        return Decision(
            "Stop buying",
            f"Sales fell {1 - trend:.0%} (last 13 weeks vs the 13 "
            "before); do not reorder. Sell what is left.",
        )
    if health == "Slow":
        return Decision("Hold", f"{row['health_reason']} Do not reorder until it sells again.")
    demand = float(row.get("forecast_daily", row.get("avg_daily_demand", 0)) or 0)
    if demand <= 0:
        return Decision("Hold", "No recent demand; do not reorder.")
    season = (
        f" Seasonal ({row['season_name']}): {row['season_reason']}"
        if bool(row.get("seasonal", False)) and row.get("season_reason")
        else ""
    )
    return Decision("Check stock", f"{row['reorder_reason']}{season}")


def decide_actions(
    plan: pd.DataFrame,
    cfg: ActionConfig | None = None,
    reorder_cfg: ReorderConfig | None = None,
) -> pd.DataFrame:
    """Add one decision per product to a classified reorder plan.

    ``plan`` must contain the features, classification and reorder columns,
    and may contain seasonality columns (``seasonal`` etc.) and ``trend_ratio``.

    Added columns: ``action, action_label, discount_pct, order_qty, cash_needed,
    reason, impact_type, impact_value, impact_text, bundle_with``.
    """
    cfg = cfg or ActionConfig()
    rcfg = reorder_cfg or ReorderConfig()
    partners = _fast_partners(plan)
    # Each fast seller anchors at most one bundle; the item with the most capital
    # tied up gets first pick.
    order = plan["stock_value_cost"].sort_values(ascending=False, kind="mergesort").index
    by_index: dict = {}
    for idx in order:
        d = decide_one(plan.loc[idx], partners, cfg, rcfg)
        if d.bundle_with:
            partners = partners[partners["sku"] != d.bundle_with]
        by_index[idx] = d
    decisions = [by_index[i] for i in plan.index]
    out = plan.copy()
    rec = pd.DataFrame([asdict(d) for d in decisions], index=plan.index)
    out["action"] = rec["action"]
    out["action_label"] = [d.label for d in decisions]
    for col in (
        "discount_pct",
        "order_qty",
        "cash_needed",
        "reason",
        "impact_type",
        "impact_value",
        "impact_text",
        "bundle_with",
    ):
        out[col] = rec[col]
    return out


def action_summary(decided: pd.DataFrame) -> pd.DataFrame:
    """Items, impact and cash needed per action, for the dashboard."""
    g = decided.groupby("action")
    out = pd.DataFrame(
        {
            "items": g.size(),
            "impact_value": g["impact_value"].sum(),
            "cash_needed": g["cash_needed"].sum(),
        }
    ).reindex(list(ACTIONS), fill_value=0)
    return out
