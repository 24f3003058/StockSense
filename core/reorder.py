"""Reorder formulas: safety stock, reorder point, order quantity, stock-out risk.

Textbook formulas, stated exactly as they are used (d = average units/day,
sigma = standard deviation of units/day, L = lead time in days):

* z             = inverse normal of the cycle service level (95 % -> 1.645)
* safety stock  = z * sigma * sqrt(L)
* reorder point = d * L + safety stock
* EOQ           = sqrt(2 * D * S / (h * c)), D = 365 * d units a year,
                  S = cost per order, h = yearly holding rate, c = unit cost
* order-up-to   = d * (L + target cover days) + safety stock - stock on hand

An item is due for reorder when it sells (d > 0) and stock <= reorder point.

Stock-out probability over a horizon H is P(demand in H > stock). Demand is
counted in whole units, so it is modelled as a count distribution matched to
the measured mean (d * H) and variance (sigma^2 * H): Poisson when the
variance is not above the mean, otherwise negative binomial. This handles
slow, lumpy items far better than a normal curve, which would give them
negative demand. Daily demand is assumed independent from day to day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.config import ReorderConfig


def z_from_service_level(service_level: float) -> float:
    """z-score for a cycle service level in (0.5, 1), e.g. 0.95 -> 1.645."""
    if not 0.5 <= service_level < 1:
        raise ValueError("Service level must be at least 50 % and below 100 %.")
    return float(stats.norm.ppf(service_level))


def safety_stock(
    z: float, sigma_daily: float | np.ndarray, lead_time_days: float | np.ndarray
) -> float | np.ndarray:
    """Safety stock = z * sigma_daily * sqrt(lead time)."""
    return z * np.asarray(sigma_daily, float) * np.sqrt(np.clip(lead_time_days, 0, None))


def reorder_point(
    daily_demand: float | np.ndarray, lead_time_days: float | np.ndarray, safety: float | np.ndarray
) -> float | np.ndarray:
    """Reorder point = demand during lead time + safety stock."""
    return np.asarray(daily_demand, float) * np.asarray(lead_time_days, float) + safety


def eoq(
    annual_demand: float | np.ndarray,
    ordering_cost: float,
    unit_cost: float | np.ndarray,
    holding_rate: float,
) -> float | np.ndarray:
    """Economic order quantity; 0 when there is no demand or no holding cost."""
    d = np.asarray(annual_demand, float)
    h = holding_rate * np.asarray(unit_cost, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.sqrt(2 * d * ordering_cost / h)
    return np.where((d > 0) & (h > 0), q, 0.0)


def stockout_probability(
    stock: float | np.ndarray,
    daily_demand: float | np.ndarray,
    sigma_daily: float | np.ndarray,
    horizon_days: float | np.ndarray,
) -> np.ndarray:
    """P(units demanded within ``horizon_days`` exceed ``stock``), in [0, 1]."""
    stock, d, s, h = np.broadcast_arrays(
        np.asarray(stock, float),
        np.asarray(daily_demand, float),
        np.asarray(sigma_daily, float),
        np.asarray(horizon_days, float),
    )
    mean = np.clip(d * h, 0, None)
    var = np.clip(s, 0, None) ** 2 * np.clip(h, 0, None)
    k = np.floor(np.clip(stock, 0, None))  # stock-out when demand >= k + 1
    prob = np.zeros(mean.shape, float)
    pos = mean > 0
    pois = pos & (var <= mean * (1 + 1e-9))  # tolerance: float noise must not pick NB
    prob[pois] = stats.poisson.sf(k[pois], mean[pois])
    nb = pos & ~pois
    if nb.any():
        r = mean[nb] ** 2 / (var[nb] - mean[nb])
        p = r / (r + mean[nb])
        prob[nb] = stats.nbinom.sf(k[nb], r, p)
    return np.clip(prob, 0.0, 1.0)


def expected_shortfall(
    stock: float | np.ndarray,
    daily_demand: float | np.ndarray,
    sigma_daily: float | np.ndarray,
    horizon_days: float | np.ndarray,
) -> np.ndarray:
    """Expected units demanded but not available within the horizon, E[max(D - stock, 0)].

    Uses the same Poisson / negative-binomial demand model as
    :func:`stockout_probability`, via E[max(D - s, 0)] = E[D] - sum_{j<s} P(D > j).
    """
    stock, d, s, h = np.broadcast_arrays(
        np.asarray(stock, float),
        np.asarray(daily_demand, float),
        np.asarray(sigma_daily, float),
        np.asarray(horizon_days, float),
    )
    flat = [a.ravel() for a in (stock, d, s, h)]
    out = np.zeros(flat[0].shape, float)
    for i, (st, di, si, hi) in enumerate(zip(*flat)):
        mean = max(di * hi, 0.0)
        if mean <= 0:
            continue
        var = max(si, 0.0) ** 2 * max(hi, 0.0)
        k = int(np.floor(max(st, 0.0)))
        if var <= mean * (1 + 1e-9):
            dist = stats.poisson(mean)
        else:
            r = mean**2 / (var - mean)
            dist = stats.nbinom(r, r / (r + mean))
        # E[min(D, k)] = sum_{j<k} P(D > j); terms beyond a far quantile are ~0.
        n_terms = min(k, int(dist.ppf(1 - 1e-9)) + 1)
        out[i] = max(mean - float(dist.sf(np.arange(n_terms)).sum()), 0.0)
    return out.reshape(stock.shape)


def days_until_stockout(stock: float | np.ndarray, daily_demand: float | np.ndarray) -> np.ndarray:
    """Expected days until stock runs out at the average speed (inf if no demand)."""
    stock = np.asarray(stock, float)
    d = np.asarray(daily_demand, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(d > 0, stock / d, np.inf)
    return out


def risk_text(prob: float, horizon_days: float) -> str:
    """Owner-friendly risk sentence, e.g. '85% chance of stock-out within 6 days'."""
    if prob < 0.005:
        return f"Under 1% chance of stock-out within {horizon_days:.0f} days"
    if prob >= 0.995 and prob < 1:  # never round a probability up to certainty
        return f"Over 99% chance of stock-out within {horizon_days:.0f} days"
    return f"{prob:.0%} chance of stock-out within {horizon_days:.0f} days"


def reorder_plan(
    feat: pd.DataFrame,
    cfg: ReorderConfig | None = None,
    demand_col: str = "avg_daily_demand",
    sigma_col: str = "daily_std",
) -> pd.DataFrame:
    """Add reorder-policy columns to a features (or classified) table.

    ``demand_col``/``sigma_col`` let the forecasting stage pass its own
    expected daily demand and uncertainty instead of the historical average.

    Added columns: ``z, safety_stock, reorder_point, eoq_qty, needs_reorder,
    suggested_order_qty, order_value_cost, days_until_stockout, risk_horizon_days,
    stockout_prob, risk_text, reorder_reason``.
    """
    cfg = cfg or ReorderConfig()
    if cfg.order_method not in ("cover", "eoq"):
        raise ValueError("order_method must be 'cover' or 'eoq'.")
    out = feat.copy()
    z = z_from_service_level(cfg.service_level)
    d = out[demand_col].astype(float).clip(lower=0).to_numpy()
    s = out[sigma_col].astype(float).clip(lower=0).fillna(0).to_numpy()
    lt = out["lead_time_days"].astype(float).clip(lower=0).to_numpy()
    known = (
        out["stock_known"].astype(bool).to_numpy()
        if "stock_known" in out
        else np.ones(len(out), dtype=bool)
    )
    stock = np.nan_to_num(out["stock_on_hand"].astype(float).clip(lower=0).to_numpy())
    cost = out["unit_cost"].astype(float).to_numpy()

    ss = safety_stock(z, s, lt)
    rop = reorder_point(d, lt, ss)
    q_eoq = eoq(365 * d, cfg.ordering_cost, cost, cfg.holding_cost_rate)
    up_to = d * (lt + cfg.target_cover_days) + ss
    need = known & (d > 0) & (stock <= rop)
    if cfg.order_method == "cover":
        qty = np.clip(up_to - stock, 0, None)
    else:
        qty = np.maximum(q_eoq, np.clip(rop - stock, 0, None))
    qty = np.where(need, np.ceil(qty - 1e-9), 0.0)

    horizon = lt if cfg.risk_horizon_days <= 0 else np.full_like(lt, cfg.risk_horizon_days)
    prob = stockout_probability(stock, d, s, horizon)

    nan = np.full(len(out), np.nan)
    prob = np.where(known, prob, nan)
    out["z"] = z
    out["safety_stock"] = ss
    out["reorder_point"] = rop
    out["eoq_qty"] = q_eoq
    out["needs_reorder"] = need
    out["order_up_to"] = up_to
    out["suggested_order_qty"] = np.where(known, qty, nan)
    out["order_value_cost"] = np.where(known, qty * cost, nan)
    out["days_until_stockout"] = np.where(known, days_until_stockout(stock, d), nan)
    out["risk_horizon_days"] = horizon
    out["stockout_prob"] = prob
    out["risk_text"] = [
        risk_text(p, h) if k else "Stock-out risk unknown (no stock count)"
        for p, h, k in zip(prob, horizon, known)
    ]
    reasons = []
    for i in range(len(out)):
        if not known[i]:
            reasons.append(
                f"No stock count provided. Keep at least {np.ceil(rop[i]):,.0f} units "
                f"(reorder point: {d[i]:.2f}/day x {lt[i]:.0f} days lead time + "
                f"{ss[i]:,.1f} safety stock); if you have fewer, order up to "
                f"{np.ceil(up_to[i]):,.0f} to cover lead time + {cfg.target_cover_days} days."
                if d[i] > 0
                else "No recent demand, so no reorder."
            )
        elif d[i] <= 0:
            reasons.append("No recent demand, so no reorder.")
        elif need[i]:
            reasons.append(
                f"Stock {stock[i]:,.0f} is at or below the reorder point {rop[i]:,.1f} "
                f"({d[i]:.2f}/day x {lt[i]:.0f} days lead time + {ss[i]:,.1f} safety stock). "
                f"Order {qty[i]:,.0f} to cover lead time + {cfg.target_cover_days} days."
                if cfg.order_method == "cover"
                else f"Stock {stock[i]:,.0f} is at or below the reorder point {rop[i]:,.1f}. "
                f"Order {qty[i]:,.0f} (economic order quantity {q_eoq[i]:,.0f})."
            )
        else:
            reasons.append(
                f"Stock {stock[i]:,.0f} is above the reorder point {rop[i]:,.1f}; "
                f"lasts about {stock[i] / d[i]:,.0f} days."
            )
    out["reorder_reason"] = reasons
    return out


def explain_formula(service_level: float) -> str:
    """One-paragraph formula statement for the UI's assumptions panel."""
    z = z_from_service_level(service_level)
    return (
        f"Safety stock = z x daily variation x sqrt(lead time), with z = {z:.3f} for a "
        f"{service_level:.0%} service level. Reorder point = daily demand x lead time + "
        "safety stock. Stock-out chance uses a count model of demand (Poisson or "
        "negative binomial) matched to the measured average and variation."
    )
