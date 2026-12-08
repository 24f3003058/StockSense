"""Features stage: turn clean sales history into per-item demand statistics.

Every later stage (classification, forecasting, reorder, actions) reads these
numbers, so they are computed once here, vectorised, and documented:

* recency      - first/last sale date, days since last sale;
* speed        - average units per day over the recent demand window;
* variability  - daily standard deviation and weekly coefficient of variation;
* intermittency- average demand interval (ADI) and CV^2 of non-zero weeks,
                 giving the Syntetos-Boylan demand pattern;
* money        - revenue, margin, stock value at cost and retail;
* cover        - days the current stock lasts at the current speed.

All weeks are counted backwards from the analysis date ("as of"), so the most
recent week is always a full 7 days ending on that date.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from core.config import FeatureConfig

# Syntetos-Boylan cut-offs (Syntetos, Boylan & Croston 2005).
SBC_ADI_CUT = 1.32
SBC_CV2_CUT = 0.49


def analysis_date(sales: pd.DataFrame) -> pd.Timestamp:
    """The "as of" date: the latest sale date in the data (not the clock)."""
    if sales.empty:
        raise ValueError("No sales rows to analyse.")
    return pd.Timestamp(sales["date"].max()).normalize()


def weekly_series(
    sales: pd.DataFrame, as_of: pd.Timestamp, weeks: int, skus: pd.Index | None = None
) -> pd.DataFrame:
    """Units sold per item per week, oldest week first.

    Returns a wide frame (rows = sku, columns = week-end dates) with zeros for
    weeks without sales. Week ``k`` covers ``as_of - 7k - 6 .. as_of - 7k``.
    """
    age = (as_of - sales["date"]).dt.days
    keep = (age >= 0) & (age < 7 * weeks)
    bucket = (age[keep] // 7).astype(int)
    grid = (
        sales.loc[keep, "qty"]
        .astype(float)
        .groupby([sales.loc[keep, "sku"], bucket])
        .sum()
        .unstack(fill_value=0.0)
    )
    grid = grid.reindex(columns=range(weeks), fill_value=0.0)
    if skus is not None:
        grid = grid.reindex(skus, fill_value=0.0)
    grid = grid[grid.columns[::-1]]  # oldest -> newest
    grid.columns = [as_of - pd.Timedelta(days=7 * k) for k in range(weeks - 1, -1, -1)]
    grid.index.name = "sku"
    return grid.astype(float)


def demand_pattern(adi: float, cv2: float) -> str:
    """Syntetos-Boylan class: smooth, erratic, intermittent, lumpy (or none)."""
    if not np.isfinite(adi):
        return "none"
    if adi < SBC_ADI_CUT:
        return "smooth" if cv2 < SBC_CV2_CUT else "erratic"
    return "intermittent" if cv2 < SBC_CV2_CUT else "lumpy"


def _daily_stats(sales: pd.DataFrame, as_of: pd.Timestamp, eff_days: pd.Series) -> pd.DataFrame:
    """Mean and std of units/day over each item's effective recent window (zeros included)."""
    age = (as_of - sales["date"]).dt.days
    daily = sales.assign(age=age).groupby(["sku", "age"])["qty"].sum().reset_index()
    daily = daily[daily["age"] < daily["sku"].map(eff_days).fillna(0)]
    daily["sq"] = daily["qty"] ** 2
    sums = daily.groupby("sku")[["qty", "sq"]].sum()
    out = pd.DataFrame({"units_window": sums["qty"], "sumsq": sums["sq"]}).reindex(
        eff_days.index, fill_value=0.0
    )
    n = eff_days.clip(lower=1).astype(float)
    mean = out["units_window"] / n
    var = (out["sumsq"] - n * mean**2) / (n - 1).clip(lower=1)
    out["avg_daily_demand"] = mean
    out["daily_std"] = np.sqrt(var.clip(lower=0))
    return out.drop(columns="sumsq")


def compute_features(
    sales: pd.DataFrame,
    products: pd.DataFrame,
    cfg: FeatureConfig | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build one row of demand features per product.

    Args:
        sales: clean sales (``date, sku, qty, unit_price`` at least).
        products: product master from :func:`core.cleaning.build_products`.
        cfg: measurement windows.
        as_of: analysis date; defaults to the latest sale date.

    Returns:
        ``products`` plus feature columns, indexed by position, one row per sku.
    """
    cfg = cfg or FeatureConfig()
    as_of = as_of or analysis_date(sales)
    sales = sales[sales["date"] <= as_of]
    prod = products.set_index("sku")
    skus = prod.index

    g = sales.groupby("sku")
    first = g["date"].min().reindex(skus)
    last = g["date"].max().reindex(skus)
    f = pd.DataFrame(index=skus)
    f["first_sale"] = first
    f["last_sale"] = last
    f["never_sold"] = last.isna()
    f["days_since_last_sale"] = (as_of - last).dt.days.astype(float)
    f["days_since_first_sale"] = (as_of - first).dt.days.astype(float)
    f["units_total"] = g["qty"].sum().reindex(skus, fill_value=0.0)
    f["revenue_total"] = (
        (sales["qty"] * sales["unit_price"])
        .groupby(sales["sku"])
        .sum()
        .reindex(skus, fill_value=0.0)
    )

    # Recent demand speed, measured only over the days the item has existed.
    eff_days = (f["days_since_first_sale"] + 1).clip(upper=cfg.demand_window_days).fillna(0)
    f["window_days"] = eff_days.astype(int)
    f = f.join(_daily_stats(sales, as_of, eff_days))
    win_start = as_of - pd.Timedelta(days=cfg.demand_window_days - 1)
    recent = sales[sales["date"] >= win_start]
    f["revenue_window"] = (
        (recent["qty"] * recent["unit_price"])
        .groupby(recent["sku"])
        .sum()
        .reindex(skus, fill_value=0.0)
    )

    # Weekly variability and intermittency over the item's own history.
    wk = weekly_series(sales, as_of, cfg.history_weeks, skus).to_numpy()
    n_weeks = np.ceil((f["days_since_first_sale"].fillna(-1).to_numpy() + 1) / 7)
    n_weeks = np.clip(n_weeks, 0, cfg.history_weeks).astype(int)
    alive = np.arange(cfg.history_weeks)[None, :] >= (cfg.history_weeks - n_weeks)[:, None]
    vals = np.where(alive, wk, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows = never-sold items
        w_mean = np.nanmean(vals, axis=1) if vals.size else np.array([])
        w_std = np.nanstd(vals, axis=1, ddof=1) if vals.size else np.array([])
        nz = np.where(vals > 0, vals, np.nan)
        nz_count = np.sum(vals > 0, axis=1)
        nz_mean = np.nanmean(nz, axis=1)
        nz_std = np.nanstd(nz, axis=1, ddof=0)
    f["weeks_observed"] = n_weeks
    f["weekly_mean"] = np.nan_to_num(w_mean, nan=0.0)
    f["weekly_std"] = np.nan_to_num(w_std, nan=0.0)
    cv = np.where((n_weeks >= cfg.min_weeks_for_cv) & (w_mean > 0), w_std / w_mean, np.nan)
    f["weekly_cv"] = cv
    f["nonzero_weeks"] = nz_count
    f["adi"] = np.where(nz_count > 0, n_weeks / np.maximum(nz_count, 1), np.inf)
    f["cv2_nonzero"] = np.where(nz_count > 1, (nz_std / nz_mean) ** 2, 0.0)
    f["demand_pattern"] = [demand_pattern(a, c) for a, c in zip(f["adi"], f["cv2_nonzero"])]

    out = prod.join(f)
    stock = out["stock_on_hand"].astype(float)
    d = out["avg_daily_demand"]
    out["days_of_cover"] = np.where(
        d > 0, stock / d.where(d > 0, 1), np.where(stock > 0, np.inf, 0.0)
    )
    out["stock_value_cost"] = stock * out["unit_cost"]
    out["stock_value_retail"] = stock * out["unit_price"]
    unknown = (
        ~out["stock_known"].astype(bool)
        if "stock_known" in out
        else pd.Series(False, index=out.index)
    )
    out.loc[unknown, ["days_of_cover", "stock_value_cost", "stock_value_retail"]] = np.nan
    price = out["unit_price"].where(out["unit_price"] > 0)
    out["margin_pct"] = ((out["unit_price"] - out["unit_cost"]) / price).fillna(0.0)
    out["as_of"] = as_of
    return out.reset_index()
