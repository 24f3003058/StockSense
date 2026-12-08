"""Forecast stage: weekly demand per product with model choice, intervals and honest metrics.

Models (all on weekly units, starting at the item's first sale):

* ``naive``  - average of the last ``naive_weeks`` weeks (the baseline);
* ``ses``    - simple exponential smoothing (ETS(A,N,N));
* ``holt``   - Holt's linear trend with damping (ETS(A,Ad,N));
* ``croston``/``sba`` - Croston's method for intermittent demand and its
  Syntetos-Boylan bias-corrected version (forecast x (1 - alpha/2)).

A year of history cannot fit a yearly seasonal component (Holt-Winters needs
at least two full cycles), so seasonality is handled by the seasonality and
action stages instead; this is stated in the UI.

Smoothing parameters are chosen by grid search on in-sample one-step squared
error. Candidates depend on the demand pattern: ETS models for smooth/erratic
items, Croston/SBA for intermittent/lumpy ones, the naive baseline always.

**Honest evaluation.** The last ``holdout_weeks`` weeks are held back.
The model for each item is chosen by WAPE over ``selection_origins`` rolling
origins *before* the holdout; the chosen model and the naive baseline are then
both scored on the untouched holdout, and those scores are what the app shows.
WAPE = sum |actual - forecast| / sum actual.

**Intervals.** Weekly variance is the in-sample one-step error variance,
widened with the horizon as sigma^2 x (1 + (h - 1) x alpha^2), and turned into
quantiles with the same count model used for stock-out risk (Poisson or
negative binomial with matching mean and variance). Holdout coverage of the
interval is reported, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from core.config import ForecastConfig

ALPHAS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9])
HOLT_GRID = np.array(
    [
        (a, b, p)
        for a in (0.1, 0.2, 0.3, 0.5, 0.7)
        for b in (0.05, 0.1, 0.2)
        for p in (0.8, 0.9, 0.98)
    ]
)
CROSTON_ALPHAS = np.array([0.05, 0.1, 0.15, 0.2, 0.3])

ETS_MODELS = ("ses", "holt")
INTERMITTENT_MODELS = ("croston", "sba")
MODEL_NAMES = {
    "naive": "Naive (last 4 weeks)",
    "ses": "Exponential smoothing",
    "holt": "Holt damped trend",
    "croston": "Croston",
    "sba": "Croston-SBA",
    "none": "No forecast (no sales)",
}


# --------------------------------------------------------------- models ----


@dataclass
class Fit:
    """A fitted model: flat or trended point forecasts plus one-step error spread."""

    model: str
    level: float
    trend: float = 0.0
    phi: float = 1.0
    alpha: float = 0.0
    sigma: float = 0.0  # std of in-sample one-step errors (weekly units)
    params: dict = field(default_factory=dict)

    def predict(self, h: int) -> np.ndarray:
        """Point forecasts for weeks 1..h ahead, never negative."""
        steps = np.arange(1, h + 1)
        if self.trend and self.phi:
            damp = np.cumsum(self.phi**steps) if self.phi != 1 else steps.astype(float)
            out = self.level + damp * self.trend
        else:
            out = np.full(h, self.level)
        return np.clip(out, 0.0, None)

    def variance(self, h: int) -> np.ndarray:
        """Forecast-error variance for weeks 1..h ahead."""
        steps = np.arange(1, h + 1)
        return self.sigma**2 * (1 + (steps - 1) * self.alpha**2)


def _init_level(y: np.ndarray) -> float:
    return float(y[: min(4, len(y))].mean())


def fit_naive(y: np.ndarray, weeks: int = 4) -> Fit:
    """Average of the last ``weeks`` weeks; sigma from its own rolling one-step errors."""
    level = float(y[-weeks:].mean())
    if len(y) > weeks:
        c = np.concatenate([[0.0], np.cumsum(y)])
        roll = (c[weeks:-1] - c[: -weeks - 1]) / weeks  # mean of the `weeks` before t
        errs = y[weeks:] - roll
        sigma = float(np.sqrt(np.mean(errs**2)))
    else:
        sigma = float(y.std()) if len(y) > 1 else 0.0
    return Fit("naive", level, sigma=sigma, params={"weeks": weeks})


def ses_path(y: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run SES for every alpha at once; returns (final levels, SSE of one-step errors)."""
    level = np.full(len(alphas), _init_level(y))
    sse = np.zeros(len(alphas))
    for v in y:
        e = v - level
        sse += e * e
        level = level + alphas * e
    return level, sse


def fit_ses(y: np.ndarray) -> Fit:
    """Simple exponential smoothing with alpha chosen by in-sample SSE."""
    level, sse = ses_path(y, ALPHAS)
    i = int(np.argmin(sse))
    return Fit(
        "ses",
        float(level[i]),
        alpha=float(ALPHAS[i]),
        sigma=float(np.sqrt(sse[i] / len(y))),
        params={"alpha": float(ALPHAS[i])},
    )


def fit_holt(y: np.ndarray) -> Fit:
    """Damped additive-trend Holt with (alpha, beta, phi) from a small grid by SSE."""
    a, b, p = HOLT_GRID[:, 0], HOLT_GRID[:, 1], HOLT_GRID[:, 2]
    level = np.full(len(HOLT_GRID), _init_level(y))
    k = min(4, len(y) // 2)
    t0 = (y[k : 2 * k].mean() - y[:k].mean()) / k if k else 0.0
    trend = np.full(len(HOLT_GRID), t0)
    sse = np.zeros(len(HOLT_GRID))
    for v in y:
        f = level + p * trend
        e = v - f
        sse += e * e
        new_level = f + a * e
        trend = p * trend + a * b * e
        level = new_level
    i = int(np.argmin(sse))
    return Fit(
        "holt",
        float(level[i]),
        trend=float(trend[i]),
        phi=float(p[i]),
        alpha=float(a[i]),
        sigma=float(np.sqrt(sse[i] / len(y))),
        params={"alpha": float(a[i]), "beta": float(b[i]), "phi": float(p[i])},
    )


def croston_path(y: np.ndarray, alphas: np.ndarray, sba: bool) -> tuple[np.ndarray, np.ndarray]:
    """Croston (or SBA) for every alpha; returns (final forecast, SSE of one-step errors)."""
    nz = np.flatnonzero(y > 0)
    n = len(alphas)
    if len(nz) == 0:
        return np.zeros(n), np.full(n, float(np.sum(y**2)))
    z = np.full(n, float(y[nz[0]]))  # demand size
    p = np.full(n, float(nz[0] + 1) if len(nz) == 1 else float(np.diff(nz).mean()))
    factor = (1 - alphas / 2) if sba else np.ones(n)
    sse = np.zeros(n)
    q = 1  # periods since last demand
    started = False
    for v in y:
        f = factor * z / p
        if started:
            sse += (v - f) ** 2
        if v > 0:
            if started:
                z = z + alphas * (v - z)
                p = p + alphas * (q - p)
            started = True
            q = 1
        else:
            q += 1
    return factor * z / p, sse


def fit_croston(y: np.ndarray, sba: bool = False) -> Fit:
    """Croston / SBA with alpha chosen by in-sample SSE."""
    fc, sse = croston_path(y, CROSTON_ALPHAS, sba)
    i = int(np.argmin(sse))
    n_err = max(len(y) - int(np.argmax(y > 0)) - 1, 1)
    return Fit(
        "sba" if sba else "croston",
        float(fc[i]),
        alpha=float(CROSTON_ALPHAS[i]),
        sigma=float(np.sqrt(sse[i] / n_err)),
        params={"alpha": float(CROSTON_ALPHAS[i])},
    )


def fit_model(name: str, y: np.ndarray, cfg: ForecastConfig) -> Fit:
    """Fit one named model to a weekly series."""
    if name == "naive":
        return fit_naive(y, cfg.naive_weeks)
    if name == "ses":
        return fit_ses(y)
    if name == "holt":
        return fit_holt(y)
    if name in ("croston", "sba"):
        return fit_croston(y, sba=name == "sba")
    raise ValueError(f"Unknown model {name!r}")


# ---------------------------------------------------------- evaluation ----


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error; NaN when nothing was sold."""
    total = float(np.sum(actual))
    return float(np.sum(np.abs(actual - forecast)) / total) if total > 0 else np.nan


def candidates_for(pattern: str) -> tuple[str, ...]:
    """Models tried for a demand pattern (naive always included)."""
    if pattern in ("intermittent", "lumpy"):
        return ("naive",) + INTERMITTENT_MODELS
    return ("naive",) + ETS_MODELS


def choose_model(y: np.ndarray, models: tuple[str, ...], cfg: ForecastConfig) -> tuple[str, dict]:
    """Pick the model with the lowest pooled WAPE over rolling origins.

    Origins end at ``len(y) - k * selection_horizon`` for k = 1..selection_origins,
    so ``y`` should already exclude the final holdout. Ties go to the simpler model
    (earlier in ``models``). Returns (model, {model: wape}).
    """
    h = cfg.selection_horizon
    errors = {m: 0.0 for m in models}
    actual_total = 0.0
    used = 0
    for k in range(cfg.selection_origins, 0, -1):
        cut = len(y) - k * h
        if cut < cfg.min_weeks:
            continue
        train, test = y[:cut], y[cut : cut + h]
        actual_total += float(test.sum())
        used += 1
        for m in models:
            errors[m] += float(np.abs(test - fit_model(m, train, cfg).predict(len(test))).sum())
    if used == 0 or actual_total <= 0:
        return "naive", {}
    scores = {m: errors[m] / actual_total for m in models}
    best = min(models, key=lambda m: (round(scores[m], 9), models.index(m)))
    return best, scores


def interval(mean: np.ndarray, var: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Central interval for count demand with the given mean and variance."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    mean = np.clip(np.asarray(mean, float), 0, None)
    var = np.clip(np.asarray(var, float), 0, None)
    lo, hi = np.zeros_like(mean), np.zeros_like(mean)
    pos = mean > 0
    pois = pos & (var <= mean * (1 + 1e-9))
    if pois.any():
        lo[pois] = stats.poisson.ppf(lo_q, mean[pois])
        hi[pois] = stats.poisson.ppf(hi_q, mean[pois])
    nb = pos & ~pois
    if nb.any():
        r = mean[nb] ** 2 / (var[nb] - mean[nb])
        pr = r / (r + mean[nb])
        lo[nb] = stats.nbinom.ppf(lo_q, r, pr)
        hi[nb] = stats.nbinom.ppf(hi_q, r, pr)
    return lo, hi


# --------------------------------------------------------------- driver ----


@dataclass
class ForecastResult:
    """Per-item summary, long-format forecasts and overall metrics."""

    summary: pd.DataFrame
    forecasts: pd.DataFrame
    metrics: dict


def _item_series(row: np.ndarray) -> np.ndarray:
    nz = np.flatnonzero(row > 0)
    return row[int(nz[0]) :] if len(nz) else row[:0]


def forecast_items(
    weekly: pd.DataFrame,
    patterns: pd.Series | None = None,
    cfg: ForecastConfig | None = None,
) -> ForecastResult:
    """Forecast every item in a wide weekly-units frame (oldest week first).

    Args:
        weekly: :func:`core.features.weekly_series` output, rows = sku.
        patterns: demand pattern per sku (from features); default "smooth".
        cfg: horizon, holdout and interval settings.
    """
    cfg = cfg or ForecastConfig()
    if not 4 <= cfg.horizon_weeks <= 12:
        raise ValueError("Forecast horizon must be between 4 and 12 weeks.")
    if not 0.5 <= cfg.interval_level < 1:
        raise ValueError("Interval level must be between 50 % and 100 %.")
    as_of = weekly.columns[-1] if len(weekly.columns) else pd.NaT
    H, HO = cfg.horizon_weeks, cfg.holdout_weeks
    future = [as_of + pd.Timedelta(days=7 * k) for k in range(1, H + 1)]
    rows, long_rows = [], []
    ho_err = {"model": 0.0, "naive": 0.0}
    ho_actual, ho_cover, ho_weeks = 0.0, 0, 0

    for sku, full in zip(weekly.index, weekly.to_numpy(dtype=float)):
        y = _item_series(full)
        pattern = patterns.get(sku, "smooth") if patterns is not None else "smooth"
        rec = {"sku": sku, "weeks_used": len(y), "selection_scores": {}}
        if y.sum() <= 0:
            fit = Fit("none", 0.0)
            rec.update(model="none", reason="No sales in the history used.")
        elif len(y) < cfg.min_weeks + HO:
            fit = fit_naive(y, cfg.naive_weeks)
            rec.update(
                model="naive",
                reason=(
                    f"Only {len(y)} weeks of history (need "
                    f"{cfg.min_weeks + HO}); using the recent average."
                ),
            )
        else:
            train, hold = y[:-HO], y[-HO:]
            models = candidates_for(pattern)
            best, scores = choose_model(train, models, cfg)
            rec["selection_scores"] = scores
            # Honest holdout: chosen model vs naive, neither saw these weeks.
            f_best = fit_model(best, train, cfg)
            pred = f_best.predict(HO)
            pred_naive = fit_naive(train, cfg.naive_weeks).predict(HO)
            lo, hi = interval(pred, f_best.variance(HO), cfg.interval_level)
            rec["holdout_wape"] = wape(hold, pred)
            rec["holdout_wape_naive"] = wape(hold, pred_naive)
            ho_err["model"] += float(np.abs(hold - pred).sum())
            ho_err["naive"] += float(np.abs(hold - pred_naive).sum())
            ho_actual += float(hold.sum())
            ho_cover += int(((hold >= lo) & (hold <= hi)).sum())
            ho_weeks += HO
            fit = fit_model(best, y, cfg)
            rec.update(
                model=best,
                reason=(
                    f"{MODEL_NAMES[best]} had the lowest backtest error for this "
                    f"{pattern} item"
                    + (
                        f" (WAPE {scores[best]:.0%} vs naive {scores['naive']:.0%})."
                        if scores
                        else "."
                    )
                ),
            )
        mean = fit.predict(H)
        var = fit.variance(H)
        lo, hi = interval(mean, var, cfg.interval_level)
        first4 = mean[: min(4, H)]
        rec.update(
            model_name=MODEL_NAMES[rec["model"]],
            params=fit.params,
            forecast_weekly=float(first4.mean()),
            forecast_daily=float(first4.mean() / 7),
            # Daily spread whose 7-day total matches the weekly one-step error variance.
            forecast_daily_std=float(np.sqrt(var[0] / 7)) if len(var) else 0.0,
            forecast_total=float(mean.sum()),
            forecast_total_lo=float(
                interval(np.array([mean.sum()]), np.array([var.sum()]), cfg.interval_level)[0][0]
            ),
            forecast_total_hi=float(
                interval(np.array([mean.sum()]), np.array([var.sum()]), cfg.interval_level)[1][0]
            ),
        )
        rec.setdefault("holdout_wape", np.nan)
        rec.setdefault("holdout_wape_naive", np.nan)
        rows.append(rec)
        for k in range(H):
            long_rows.append((sku, future[k], mean[k], lo[k], hi[k]))

    summary = pd.DataFrame(rows)
    if len(summary):
        summary["beats_naive"] = summary["holdout_wape"] < summary["holdout_wape_naive"]
    forecasts = pd.DataFrame(long_rows, columns=["sku", "week_end", "forecast", "lo", "hi"])
    metrics = {
        "items": int(len(summary)),
        "items_evaluated": int(summary["holdout_wape"].notna().sum()) if len(summary) else 0,
        "holdout_weeks": HO,
        "horizon_weeks": H,
        "interval_level": cfg.interval_level,
        "wape_model": ho_err["model"] / ho_actual if ho_actual > 0 else np.nan,
        "wape_naive": ho_err["naive"] / ho_actual if ho_actual > 0 else np.nan,
        "interval_coverage": ho_cover / ho_weeks if ho_weeks else np.nan,
        "models_used": summary["model"].value_counts().to_dict() if len(summary) else {},
    }
    if ho_actual > 0:
        metrics["beats_naive_overall"] = bool(metrics["wape_model"] < metrics["wape_naive"])
        # Among items where a model other than naive was chosen (naive vs naive is a tie).
        alt = summary[summary["holdout_wape"].notna() & (summary["model"] != "naive")]
        metrics["items_with_model"] = int(len(alt))
        metrics["share_models_beating_naive"] = (
            float(alt["beats_naive"].mean()) if len(alt) else np.nan
        )
    return ForecastResult(summary=summary, forecasts=forecasts, metrics=metrics)


def metrics_text(m: dict) -> str:
    """One honest sentence about forecast accuracy for the UI."""
    if not m.get("items_evaluated"):
        return "Not enough history to measure forecast accuracy yet."
    better = m["wape_model"] < m["wape_naive"]
    verdict = "better than" if better else "NOT better than"
    return (
        f"On the last {m['holdout_weeks']} weeks (held back, never used to choose models), "
        f"chosen models had {m['wape_model']:.1%} weighted error vs {m['wape_naive']:.1%} for "
        f"the naive 4-week average: {verdict} the baseline. The "
        f"{m['interval_level']:.0%} range contained {m['interval_coverage']:.0%} of actual "
        f"weeks across {m['items_evaluated']} items."
    )
