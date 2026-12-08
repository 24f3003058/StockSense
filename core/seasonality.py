"""Seasonality and trend detection from one year of weekly sales.

With about 12 months of data a season cannot be *proven* to repeat, so the
rules are deliberately conservative and every flag carries its evidence.

* **Peak window**: the ``peak_weeks`` consecutive weeks (default 8) with the
  most units. Spread evenly, 8 of 52 weeks would hold 15 % of sales.
* **Festival match**: the best single week falls in the 4 weeks before (or
  1 week after) a known festival *and* the peak is sharp (best 3 weeks hold
  >= 60 % of the peak window). A broad monsoon peak that happens to contain
  Raksha Bandhan is therefore not called a Rakhi item.
* **Seasonal** when the peak window holds >= ``peak_share_min`` (45 %) of the
  item's units, it sold >= ``min_units``, and the shape is a real season:
    - sales before and after the window (where there are 2+ weeks of them)
      run at most half the peak rate: it rose and it fell. This applies to
      festival matches too, so a fad that died near Holi is not a Holi item;
    - peak at the very start of the file: only if sales are climbing back now
      (a fad that died looks the same otherwise);
    - peak still running at the end of the file: only with a festival match
      (otherwise it is a rising trend, not a proven season).
  Items first sold under ``min_weeks`` weeks ago need a festival match too.
* **Season name**: the matched festival, else the weather season of the
  peak's middle month (Monsoon Jun-Sep, Winter Nov-Feb, Summer Mar-May).
* **Next season** starts on the next festival date (same offset as last
  year) or 364 days after last year's peak start.
* **Status**: ``in_season`` when recent sales run at >= 30 % of the peak rate
  and the season is near (inside the peak or starting within
  ``preseason_days``); ``pre_season`` when it starts within ``preseason_days``;
  otherwise ``off_season``.
* **Trend**: average weekly units in the last 13 weeks / the 13 before (only
  when the earlier 13 weeks sold at least 13 units, so noise is not a trend).
* **Recent rate**: units/day over the last 2 weeks, used to price off-season
  clearance (a 90-day average would still include the festival rush).

Festival dates are approximate and should be checked against a local calendar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Approximate festival dates (check against a local panchang/calendar).
FESTIVALS: dict[str, tuple[str, ...]] = {
    "Holi": ("2025-03-14", "2026-03-04", "2027-03-22", "2028-03-11"),
    "Raksha Bandhan": ("2025-08-09", "2026-08-28", "2027-08-17", "2028-08-05"),
    "Diwali": ("2025-10-20", "2026-11-08", "2027-10-29", "2028-10-17"),
}

_WEATHER = {
    6: "Monsoon",
    7: "Monsoon",
    8: "Monsoon",
    9: "Monsoon",
    11: "Winter",
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Summer",
    4: "Summer",
    5: "Summer",
    10: "Autumn",
}


@dataclass(frozen=True)
class SeasonConfig:
    """Thresholds for the seasonality rules above."""

    peak_weeks: int = 8
    peak_share_min: float = 0.45
    min_units: float = 10.0
    min_weeks: int = 30
    off_peak_ratio: float = 0.50
    sharp_share: float = 0.60
    in_season_rate: float = 0.30
    preseason_days: int = 45
    trend_weeks: int = 13
    trend_min_units: float = 13.0  # earlier quarter must average ~1 unit/week
    recent_weeks: int = 2


def _next_festival(name: str, after: pd.Timestamp) -> pd.Timestamp | None:
    for d in FESTIVALS[name]:
        ts = pd.Timestamp(d)
        if ts > after:
            return ts
    return None


def _match_festival(
    units: np.ndarray, week_ends: list[pd.Timestamp], i: int, cfg: SeasonConfig
) -> tuple[str, pd.Timestamp] | None:
    """Festival whose date sits just after the sharp best week of the peak window."""
    k = cfg.peak_weeks
    win = units[i : i + k]
    if win.sum() <= 0 or np.sort(win)[-3:].sum() / win.sum() < cfg.sharp_share:
        return None
    best_end = week_ends[i + int(np.argmax(win))]
    for fest, dates in FESTIVALS.items():
        for d in map(pd.Timestamp, dates):
            if d - pd.Timedelta(days=28) <= best_end <= d + pd.Timedelta(days=13):
                return fest, d
    return None


def _empty(reason: str) -> dict:
    return {
        "seasonal": False,
        "season_name": "",
        "peak_start": pd.NaT,
        "peak_end": pd.NaT,
        "peak_share": np.nan,
        "peak_units": 0.0,
        "next_season_start": pd.NaT,
        "days_to_next_season": np.nan,
        "season_status": "none",
        "season_reason": reason,
    }


def _season_one(
    units: np.ndarray, week_ends: list[pd.Timestamp], as_of: pd.Timestamp, cfg: SeasonConfig
) -> dict:
    total = float(units.sum())
    n, k = len(units), cfg.peak_weeks
    if n < 2 * k or total < cfg.min_units:
        return _empty("Not enough sales to judge seasonality.")
    window = np.convolve(units, np.ones(k), mode="valid")  # window i covers weeks i..i+k-1
    i = int(np.argmax(window))
    peak_units = float(window[i])
    share = peak_units / total
    ps = week_ends[i] - pd.Timedelta(days=6)
    pe = week_ends[i + k - 1]
    peak_rate = peak_units / k
    recent_rate = float(units[-2:].mean())
    returning = recent_rate >= cfg.in_season_rate * peak_rate
    first_week = int(np.flatnonzero(units)[0])
    fest = _match_festival(units, week_ends, i, cfg)
    base = {"peak_start": ps, "peak_end": pe, "peak_share": share, "peak_units": peak_units}

    def reject(reason: str) -> dict:
        return {**_empty(reason), **base}

    if share < cfg.peak_share_min:
        return reject(f"Sales are spread through the year (best {k} weeks = {share:.0%}).")
    if n - first_week < cfg.min_weeks and fest is None:
        return reject("Item is too new to tell a season from a trend.")
    before, after = units[first_week:i], units[i + k :]
    at_start = len(before) < 2
    at_end = len(after) < 2
    if fest is None and at_start and not returning:
        return reject(
            "Sales were concentrated at the start of the file and have not come "
            "back, which looks like a fad rather than a season."
        )
    if fest is None and at_end:
        return reject(
            "Sales are highest right now; that is a rising trend until a full season has been seen."
        )
    sides = [x.mean() for x in (before, after) if len(x) >= 2]
    if sides and max(sides) > cfg.off_peak_ratio * peak_rate:
        return reject(
            "Sales did not rise and fall around the peak, so it is not treated as seasonal."
        )

    if fest is not None:
        name, fest_day = fest
        nxt = _next_festival(name, as_of)
        next_start = nxt - (fest_day - ps) if nxt is not None else ps + pd.Timedelta(days=364)
    else:
        name = _WEATHER[(ps + (pe - ps) / 2).month]
        next_start = ps + pd.Timedelta(days=364)
    while next_start + pd.Timedelta(days=7 * k) < as_of:
        next_start += pd.Timedelta(days=364)
    days_next = max(0, (next_start - as_of).days)
    near = days_next <= cfg.preseason_days or ps <= as_of <= pe
    if returning and near:
        status = "in_season"
    elif days_next <= cfg.preseason_days:
        status = "pre_season"
    else:
        status = "off_season"
    return {
        **base,
        "seasonal": True,
        "season_name": name,
        "next_season_start": next_start,
        "days_to_next_season": float(days_next),
        "season_status": status,
        "season_reason": (
            f"{name} item: {share:.0%} of the year's units sold in {k} weeks "
            f"({ps:%d %b} to {pe:%d %b %Y})."
        ),
    }


def _off_peak_rate(units: np.ndarray, row: dict, week_ends: list[pd.Timestamp]) -> float:
    """Units/day outside last season's peak window, since the item first sold."""
    if not row.get("seasonal") or units.sum() <= 0:
        return np.nan
    first = int(np.flatnonzero(units)[0])
    in_peak = np.array([row["peak_start"] <= w <= row["peak_end"] for w in week_ends])
    mask = ~in_peak & (np.arange(len(units)) >= first)
    return float(units[mask].sum() / (7 * mask.sum())) if mask.any() else np.nan


def detect_seasonality(
    weekly: pd.DataFrame, as_of: pd.Timestamp, cfg: SeasonConfig | None = None
) -> pd.DataFrame:
    """Seasonality and trend per item from a wide weekly-units frame (oldest week first).

    Args:
        weekly: output of :func:`core.features.weekly_series` (rows = sku).
        as_of: analysis date.

    Returns:
        Frame indexed by sku with ``seasonal, season_name, season_status,
        days_to_next_season, next_season_start, peak_units, peak_share,
        season_reason, trend_ratio, recent_daily_rate, off_peak_daily_rate``.
    """
    cfg = cfg or SeasonConfig()
    week_ends = list(weekly.columns)
    rows = {}
    for sku, units in zip(weekly.index, weekly.to_numpy(dtype=float)):
        if units.sum() > 0:
            row = _season_one(units, week_ends, as_of, cfg)
            nz = np.flatnonzero(units)
            hist = units[int(nz[0]) :]
        else:
            row = _empty("No sales in the last year.")
            hist = units[:0]
        t = cfg.trend_weeks
        if len(hist) >= 2 * t and hist[-2 * t : -t].sum() >= cfg.trend_min_units:
            row["trend_ratio"] = float(hist[-t:].mean() / hist[-2 * t : -t].mean())
        else:
            row["trend_ratio"] = np.nan
        row["recent_daily_rate"] = float(units[-cfg.recent_weeks :].sum() / (7 * cfg.recent_weeks))
        row["off_peak_daily_rate"] = _off_peak_rate(units, row, week_ends)
        rows[sku] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "sku"
    return out
