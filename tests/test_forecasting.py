"""Tests for forecasting models, model choice, intervals and honest metrics."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing

from core.config import ForecastConfig
from core.features import weekly_series
from core.forecasting import (
    choose_model,
    croston_path,
    fit_croston,
    fit_holt,
    fit_naive,
    fit_ses,
    forecast_items,
    interval,
    metrics_text,
    ses_path,
    wape,
)
from tests.test_features import sample_features  # noqa: F401  (shared fixture)

AS_OF = pd.Timestamp("2026-11-30")
WEEKS = [AS_OF - pd.Timedelta(days=7 * k) for k in range(51, -1, -1)]


def _weekly(**series: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(series, index=WEEKS[-len(next(iter(series.values()))) :]).T.astype(float)


# ------------------------------------------------- models vs statsmodels ----


def test_ses_matches_statsmodels() -> None:
    y = np.random.default_rng(0).poisson(8, 40).astype(float)
    level, _ = ses_path(y, np.array([0.3]))
    sm = SimpleExpSmoothing(y, initialization_method="known", initial_level=y[:4].mean()).fit(
        smoothing_level=0.3, optimized=False
    )
    assert level[0] == pytest.approx(sm.forecast(1)[0])


def test_holt_damped_matches_statsmodels() -> None:
    y = (np.arange(40) * 0.5 + np.random.default_rng(1).normal(0, 1, 40) + 10).clip(0)
    fit = fit_holt(y)
    a, b, phi = fit.params["alpha"], fit.params["beta"], fit.params["phi"]
    t0 = (y[4:8].mean() - y[:4].mean()) / 4
    sm = Holt(
        y,
        damped_trend=True,
        initialization_method="known",
        initial_level=y[:4].mean(),
        initial_trend=t0,
    ).fit(smoothing_level=a, smoothing_trend=b, damping_trend=phi, optimized=False)
    assert fit.predict(6) == pytest.approx(np.clip(sm.forecast(6), 0, None), rel=1e-9)


def test_holt_follows_a_trend_better_than_ses() -> None:
    y = np.arange(30, dtype=float) * 2 + 5
    assert abs(fit_holt(y).predict(1)[0] - 65) < abs(fit_ses(y).predict(1)[0] - 65)


def test_croston_by_hand_and_sba_correction() -> None:
    y = np.array([0, 4, 0, 0, 6, 0, 2], float)
    a = np.array([0.5])
    # Init size 4, interval = mean gap of (1, 4, 6) = 2.5. Update at 6 (q=3): z=5, p=2.75.
    # Update at 2 (q=2): z=3.5, p=2.375.
    fc, _ = croston_path(y, a, sba=False)
    assert fc[0] == pytest.approx(3.5 / 2.375)
    fc_sba, _ = croston_path(y, a, sba=True)
    assert fc_sba[0] == pytest.approx(3.5 / 2.375 * 0.75)
    assert fit_croston(y, sba=True).model == "sba"


def test_naive_is_recent_average() -> None:
    y = np.array([1, 1, 1, 1, 10, 10, 10, 10], float)
    f = fit_naive(y, 4)
    assert f.predict(3).tolist() == [10.0, 10.0, 10.0]
    assert f.sigma > 0


def test_forecasts_never_negative() -> None:
    y = np.linspace(30, 0, 30)
    assert (fit_holt(y).predict(12) >= 0).all()


def test_variance_grows_with_horizon() -> None:
    f = fit_ses(np.random.default_rng(2).poisson(5, 40).astype(float))
    v = f.variance(8)
    assert v[0] == pytest.approx(f.sigma**2) and np.all(np.diff(v) >= 0)


# ---------------------------------------------------- selection & metrics ----


def test_wape() -> None:
    assert wape(np.array([10, 10]), np.array([8, 13])) == pytest.approx(0.25)
    assert np.isnan(wape(np.zeros(3), np.ones(3)))


def test_choose_model_prefers_trend_model_on_trend() -> None:
    y = np.arange(40, dtype=float) * 3 + 10
    best, scores = choose_model(y, ("naive", "ses", "holt"), ForecastConfig())
    assert best == "holt" and scores["holt"] < scores["naive"]


def test_choose_model_tie_goes_to_simplest() -> None:
    best, _ = choose_model(np.full(40, 5.0), ("naive", "ses", "holt"), ForecastConfig())
    assert best == "naive"


def test_holdout_never_influences_model_choice() -> None:
    rng = np.random.default_rng(3)
    base = rng.poisson(6, 52).astype(float)
    wild = base.copy()
    wild[-8:] = 100  # change only the holdout weeks
    r1 = forecast_items(_weekly(a=base)).summary.iloc[0]
    r2 = forecast_items(_weekly(a=wild)).summary.iloc[0]
    assert r1["model"] == r2["model"] and r1["selection_scores"] == r2["selection_scores"]
    assert r2["holdout_wape"] != r1["holdout_wape"]


def test_intermittent_items_use_croston_family_candidates() -> None:
    y = np.zeros(52)
    y[::5] = 3
    r = forecast_items(_weekly(i=y), pd.Series({"i": "intermittent"})).summary.iloc[0]
    assert set(r["selection_scores"]) == {"naive", "croston", "sba"}


def test_no_sales_and_short_history() -> None:
    short = np.zeros(52)
    short[-10:] = 4
    out = forecast_items(_weekly(none=np.zeros(52), short=short)).summary.set_index("sku")
    assert out.loc["none", "model"] == "none" and out.loc["none", "forecast_daily"] == 0
    assert out.loc["short", "model"] == "naive" and "Only 10 weeks" in out.loc["short", "reason"]
    assert np.isnan(out.loc["short", "holdout_wape"])


def test_bad_config_rejected() -> None:
    with pytest.raises(ValueError):
        forecast_items(_weekly(a=np.ones(52)), cfg=ForecastConfig(horizon_weeks=20))
    with pytest.raises(ValueError):
        forecast_items(_weekly(a=np.ones(52)), cfg=ForecastConfig(interval_level=0.3))


def test_output_shapes_and_future_weeks() -> None:
    cfg = ForecastConfig(horizon_weeks=6)
    r = forecast_items(_weekly(a=np.full(52, 7.0), b=np.full(52, 2.0)), cfg=cfg)
    assert len(r.forecasts) == 12
    assert r.forecasts["week_end"].min() == AS_OF + pd.Timedelta(days=7)
    assert (r.forecasts["lo"] <= r.forecasts["forecast"] + 1e-9).all()
    assert (r.forecasts["hi"] >= r.forecasts["forecast"] - 1).all()
    s = r.summary.set_index("sku")
    assert s.loc["a", "forecast_daily"] == pytest.approx(1.0)
    assert (
        s.loc["a", "forecast_total_lo"]
        <= s.loc["a", "forecast_total"]
        <= s.loc["a", "forecast_total_hi"]
    )


# -------------------------------------------------------------- intervals ----


def test_interval_poisson_and_negative_binomial() -> None:
    lo, hi = interval(np.array([10.0, 10.0, 0.0]), np.array([10.0, 40.0, 0.0]), 0.8)
    assert lo[0] < 10 < hi[0] and hi[1] - lo[1] > hi[0] - lo[0]
    assert lo[2] == hi[2] == 0


def test_interval_coverage_close_to_nominal_on_poisson_data() -> None:
    rng = np.random.default_rng(4)
    weekly = pd.DataFrame(rng.poisson(6, (200, 52)), columns=WEEKS).astype(float)
    m = forecast_items(weekly, cfg=ForecastConfig(interval_level=0.8)).metrics
    assert 0.70 <= m["interval_coverage"] <= 0.92


# --------------------------------------------------------------- demo data ----


def test_demo_metrics_are_reported_honestly(sample_features: pd.DataFrame) -> None:  # noqa: F811
    from core.cleaning import clean_sales
    from core.ingest import read_table
    from tests.test_features import DATA

    sales = clean_sales(
        read_table((DATA / "sample_sales.csv").read_bytes(), "s.csv").frame,
        today=pd.Timestamp("2026-12-01"),
    ).data
    wk = weekly_series(sales, AS_OF, 52, pd.Index(sample_features["sku"]))
    r = forecast_items(wk, sample_features.set_index("sku")["demand_pattern"])
    m = r.metrics
    assert m["items"] == 150 and m["items_evaluated"] > 100
    assert 0 < m["wape_model"] < 1.5 and 0 < m["wape_naive"] < 1.5
    assert 0.6 <= m["interval_coverage"] <= 0.98
    text = metrics_text(m)
    assert ("better than" in text) and ("held back" in text)
    assert set(r.summary["model"]) <= {"naive", "ses", "holt", "croston", "sba", "none"}


def test_metrics_text_admits_when_baseline_wins() -> None:
    m = {
        "items_evaluated": 5,
        "holdout_weeks": 8,
        "wape_model": 0.5,
        "wape_naive": 0.4,
        "interval_level": 0.8,
        "interval_coverage": 0.8,
    }
    assert "NOT better than" in metrics_text(m)


def test_forecast_speed_1000_items() -> None:
    rng = np.random.default_rng(5)
    weekly = pd.DataFrame(rng.poisson(3, (1000, 52)), columns=WEEKS).astype(float)
    t = time.perf_counter()
    forecast_items(weekly)
    assert time.perf_counter() - t < 15
