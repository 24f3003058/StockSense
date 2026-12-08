"""Tests for season and trend detection (core.seasonality)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.seasonality import SeasonConfig, detect_seasonality

AS_OF = pd.Timestamp("2026-11-30")
WEEKS = [AS_OF - pd.Timedelta(days=7 * k) for k in range(51, -1, -1)]


def _detect(**series: np.ndarray) -> pd.DataFrame:
    weekly = pd.DataFrame({k: v for k, v in series.items()}, index=WEEKS).T.astype(float)
    return detect_seasonality(weekly, AS_OF)


def _weeks_between(start: str, end: str) -> np.ndarray:
    w = pd.Series(WEEKS)
    return ((w >= pd.Timestamp(start)) & (w <= pd.Timestamp(end))).to_numpy()


def test_flat_item_is_not_seasonal() -> None:
    r = _detect(flat=np.full(52, 5.0)).loc["flat"]
    assert not r["seasonal"] and "spread" in r["season_reason"]


def test_holi_spike_is_seasonal_and_off_season() -> None:
    u = np.full(52, 0.2)
    u[_weeks_between("2026-02-12", "2026-03-08")] = [10, 25, 40, 30][: _weeks_between(
        "2026-02-12", "2026-03-08").sum()]
    r = _detect(holi=u).loc["holi"]
    assert r["seasonal"] and r["season_name"] == "Holi"
    assert r["season_status"] == "off_season"
    # Next season is anchored on Holi 2027 (22 Mar), a few weeks before it.
    assert pd.Timestamp("2027-01-20") <= r["next_season_start"] <= pd.Timestamp("2027-03-22")
    assert r["days_to_next_season"] > 45


def test_broad_monsoon_peak_is_not_called_rakhi() -> None:
    u = np.full(52, 0.1)
    u[_weeks_between("2026-06-01", "2026-09-30")] = 4.0
    u[_weeks_between("2026-07-01", "2026-08-31")] = 7.0  # Raksha Bandhan (28 Aug) inside
    r = _detect(umbrella=u).loc["umbrella"]
    assert r["seasonal"] and r["season_name"] == "Monsoon"


def test_fad_that_died_is_not_seasonal() -> None:
    u = np.zeros(52)
    u[:9] = 8.0
    r = _detect(fad=u).loc["fad"]
    assert not r["seasonal"] and "fad" in r["season_reason"]


def test_steady_then_stopped_near_holi_is_not_holi() -> None:
    u = np.zeros(52)
    u[:14] = 4.0  # steady Dec-Feb, then nothing
    r = _detect(stopped=u).loc["stopped"]
    assert not r["seasonal"]


def test_winter_item_returning_is_in_season() -> None:
    u = np.full(52, 0.1)
    u[:9] = 10.0  # Dec-Jan last year
    u[-3:] = 6.0  # selling again now
    r = _detect(sweater=u).loc["sweater"]
    assert r["seasonal"] and r["season_name"] == "Winter"
    assert r["season_status"] == "in_season"


def test_rising_trend_is_not_a_season() -> None:
    u = np.linspace(0.5, 12, 52) ** 2 / 6
    r = _detect(rising=u).loc["rising"]
    assert not r["seasonal"]
    assert r["trend_ratio"] > 1.2


def test_falling_trend_ratio() -> None:
    u = np.concatenate([np.full(26, 6.0), np.full(13, 6.0), np.full(13, 2.0)])
    r = _detect(falling=u).loc["falling"]
    assert r["trend_ratio"] == 2.0 / 6.0


def test_trend_ignored_on_tiny_volume() -> None:
    u = np.zeros(52)
    u[[30, 35, 45]] = 1.0
    r = _detect(tiny=u).loc["tiny"]
    assert np.isnan(r["trend_ratio"])


def test_too_few_units_and_no_sales() -> None:
    u = np.zeros(52)
    u[10] = 3
    out = _detect(few=u, none=np.zeros(52))
    assert not out.loc["few", "seasonal"] and not out.loc["none", "seasonal"]
    assert out.loc["none", "recent_daily_rate"] == 0


def test_recent_rate_uses_last_two_weeks() -> None:
    u = np.zeros(52)
    u[-2:] = [7, 14]
    r = detect_seasonality(pd.DataFrame([u], index=["x"], columns=WEEKS), AS_OF,
                           SeasonConfig()).loc["x"]
    assert r["recent_daily_rate"] == 21 / 14
