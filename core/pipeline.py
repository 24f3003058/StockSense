"""The automated pipeline: ingest -> validate -> clean -> features -> forecast ->
classify -> decide -> report.

Every stage records its status, duration, rows in/out and warnings. A stage
that fails stops the run with a plain-language message naming the stage;
later stages are marked "skipped", and if a previous good result is passed in
it is kept on screen. Runs are deterministic: the same files, settings and
date give the same numbers (an input fingerprint is stored with each run, and
repeated runs are served from a small in-memory cache). Every run, cached or
not, is logged to the run history.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.actions import decide_actions
from core.classification import classify
from core.cleaning import (
    HEADER_HINT_WORDS,
    SALES_REQUIRED,
    STOCK_REQUIRED,
    CleaningError,
    build_products,
    clean_sales,
    clean_stock,
    map_columns,
    parse_dates,
    parse_numbers,
)
from core.config import PipelineConfig
from core.features import compute_features, weekly_series
from core.forecasting import forecast_items, metrics_text
from core.history import RunStore
from core.ingest import IngestError, read_table
from core.reorder import reorder_plan
from core.report import build_report
from core.seasonality import detect_seasonality

log = logging.getLogger("stocksense.pipeline")

STAGES = ("ingest", "validate", "clean", "features", "forecast", "classify", "decide", "report")
STAGE_LABELS = {
    "ingest": "Read files",
    "validate": "Check columns",
    "clean": "Clean data",
    "features": "Measure demand",
    "forecast": "Forecast",
    "classify": "Classify & reorder maths",
    "decide": "Decide actions",
    "report": "Money report",
}
DEMO_DIR = Path(__file__).resolve().parents[1] / "data"
_CACHE: OrderedDict[str, PipelineResult] = OrderedDict()
_CACHE_SIZE = 8


@dataclass(frozen=True)
class InputFile:
    """An uploaded file: its name (for type checks and messages) and raw bytes."""

    name: str
    data: bytes


@dataclass
class StageResult:
    """What one stage did."""

    name: str
    status: str = "pending"  # ok | warning | failed | skipped
    duration_s: float = 0.0
    rows_in: int | None = None
    rows_out: int | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def label(self) -> str:
        return STAGE_LABELS.get(self.name, self.name)


@dataclass
class PipelineResult:
    """Outcome of one run: stage log, tables for the UI, headline report."""

    run_id: str
    started_at: str
    status: str  # success | warning | failed
    stages: list[StageResult]
    outputs: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""
    source: str = ""
    duration_s: float = 0.0
    failed_stage: str | None = None
    error: str | None = None
    reused: bool = False
    using_previous: bool = False
    # Column headers of the files as read, kept even when a later stage fails, so the
    # owner can fix the column mapping and run again.
    input_headers: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status != "failed"

    @property
    def warnings(self) -> list[str]:
        return [w for s in self.stages for w in s.warnings]


class StageError(Exception):
    """A stage failed with a message meant for the shop owner."""


def load_demo_inputs() -> tuple[InputFile, InputFile]:
    """The bundled SYNTHETIC demo sales and stock files."""
    return (
        InputFile("sample_sales.csv", (DEMO_DIR / "sample_sales.csv").read_bytes()),
        InputFile("sample_stock.csv", (DEMO_DIR / "sample_stock.csv").read_bytes()),
    )


def fingerprint(
    sales: InputFile,
    stock: InputFile | None,
    config: PipelineConfig,
    overrides: dict | None,
    today: pd.Timestamp,
) -> str:
    """SHA-256 of everything that determines the result."""
    h = hashlib.sha256()
    h.update(sales.data)
    h.update(b"|stock|" + (stock.data if stock else b""))
    h.update(json.dumps(config.to_dict(), sort_keys=True, default=str).encode())
    h.update(json.dumps(overrides or {}, sort_keys=True).encode())
    h.update(str(today.date()).encode())
    return h.hexdigest()


# ----------------------------------------------------------------- stages ----


def _validate_table(
    raw: pd.DataFrame,
    required: tuple[str, ...],
    what: str,
    cfg: PipelineConfig,
    override: dict | None,
) -> list[str]:
    """Check the columns can be understood before cleaning; return warnings."""
    cm = map_columns(list(raw.columns), cfg.cleaning.fuzzy_cutoff, override)
    fields = cm.field_to_header()
    if "sku" not in fields and "product_name" in fields:
        fields["sku"] = fields["product_name"]
    missing = [f for f in required if f not in fields]
    if missing:
        nice = {
            "date": "date",
            "sku": "item code or name",
            "qty": "quantity sold",
            "stock_on_hand": "current stock",
        }
        raise StageError(
            f"The {what} file has no column for: "
            f"{', '.join(nice.get(m, m) for m in missing)}. Columns found: "
            f"{', '.join(map(str, raw.columns[:12]))}. Pick the right columns under "
            "'Fix column mapping' on the Data screen."
        )
    warns = [
        f"{what.title()} column '{h}' was read as {f.replace('_', ' ')} "
        f"({cm.scores[h]:.0%} sure). Please check."
        for h, f in cm.mapping.items()
        if cm.scores[h] < 0.9
    ]
    sample = raw.head(2000)
    if "date" in required:
        ok = parse_dates(sample[fields["date"]], cfg.cleaning.dayfirst).notna().mean()
        if ok < 0.5:
            raise StageError(
                f"Only {ok:.0%} of dates in column '{fields['date']}' could be read. "
                "Use a format like 25-11-2026."
            )
        if ok < 0.95:
            warns.append(f"{1 - ok:.0%} of sampled dates could not be read and will be dropped.")
    num_field = "qty" if "qty" in required else "stock_on_hand"
    ok = parse_numbers(sample[fields[num_field]]).notna().mean()
    if ok < 0.5:
        raise StageError(f"Only {ok:.0%} of values in column '{fields[num_field]}' are numbers.")
    return warns


def _run_stages(
    sales_in: InputFile,
    stock_in: InputFile | None,
    cfg: PipelineConfig,
    overrides: dict,
    today: pd.Timestamp,
) -> tuple[list[StageResult], dict, dict]:
    stages = [StageResult(n) for n in STAGES]
    out: dict[str, Any] = {}
    report: dict[str, Any] = {}

    def run(i: int, fn: Callable[[StageResult], None]) -> None:
        st = stages[i]
        t = time.perf_counter()
        try:
            fn(st)
            st.status = "warning" if st.warnings else "ok"
        except (StageError, IngestError, CleaningError) as e:
            st.status, st.error = "failed", str(e)
        except Exception as e:  # unexpected: keep the owner message plain, log the detail
            log.exception("Stage %s failed", st.name)
            st.status = "failed"
            st.error = (
                f"Something went wrong while running '{st.label}' ({type(e).__name__}). "
                "Your previous results are kept. Please check the file and try again."
            )
        finally:
            st.duration_s = round(time.perf_counter() - t, 4)
        if st.status == "failed":
            raise StageError(st.error)

    def ingest(st: StageResult) -> None:
        r = read_table(sales_in.data, sales_in.name, cfg.ingest, HEADER_HINT_WORDS)
        out["raw_sales"] = r.frame
        out["headers"] = {"sales": [str(c) for c in r.frame.columns]}
        st.warnings += r.warnings
        st.rows_out = len(r.frame)
        if stock_in is not None:
            k = read_table(stock_in.data, stock_in.name, cfg.ingest, HEADER_HINT_WORDS)
            out["raw_stock"] = k.frame
            out["headers"]["stock"] = [str(c) for c in k.frame.columns]
            st.warnings += [f"Stock file: {w}" for w in k.warnings]
        else:
            st.warnings.append("No stock file given: stock is read from the sales file if present.")
        st.rows_in = st.rows_out

    def validate(st: StageResult) -> None:
        st.rows_in = st.rows_out = len(out["raw_sales"])
        st.warnings += _validate_table(
            out["raw_sales"], SALES_REQUIRED, "sales", cfg, overrides.get("sales")
        )
        if "raw_stock" in out:
            st.warnings += _validate_table(
                out["raw_stock"], STOCK_REQUIRED, "stock", cfg, overrides.get("stock")
            )

    def clean(st: StageResult) -> None:
        s = clean_sales(out["raw_sales"], cfg.cleaning, overrides.get("sales"), today)
        k = (
            clean_stock(out["raw_stock"], cfg.cleaning, overrides.get("stock"))
            if "raw_stock" in out
            else None
        )
        products, pw = build_products(s.data, k.data if k else None, cfg.assumptions)
        out.update(
            sales=s.data,
            products=products,
            clean_reports={"sales": s.report.to_dict(), "stock": k.report.to_dict() if k else None},
        )
        st.rows_in, st.rows_out = s.report.rows_in, s.report.rows_out
        st.warnings += s.report.warnings + (k.report.warnings if k else []) + pw

    def features(st: StageResult) -> None:
        feat = compute_features(out["sales"], out["products"], cfg.features)
        as_of = feat["as_of"].iloc[0]
        weekly = weekly_series(
            out["sales"], as_of, cfg.features.history_weeks, pd.Index(feat["sku"])
        )
        out.update(
            features=feat, weekly=weekly, as_of=as_of, seasonality=detect_seasonality(weekly, as_of)
        )
        st.rows_in, st.rows_out = len(out["sales"]), len(feat)
        n_season = int(out["seasonality"]["seasonal"].sum())
        if len(weekly.columns) and (as_of - out["sales"]["date"].min()).days < 180:
            st.warnings.append(
                "Less than 6 months of sales: seasonality and forecasts are less reliable."
            )
        out["seasonal_items"] = n_season

    def forecast(st: StageResult) -> None:
        fr = forecast_items(
            out["weekly"], out["features"].set_index("sku")["demand_pattern"], cfg.forecast
        )
        out.update(
            forecast_summary=fr.summary,
            forecasts=fr.forecasts,
            forecast_metrics=fr.metrics,
            forecast_text=metrics_text(fr.metrics),
        )
        st.rows_in, st.rows_out = len(out["features"]), len(fr.forecasts)
        m = fr.metrics
        if m.get("items_evaluated") and not m.get("beats_naive_overall", True):
            st.warnings.append(
                "Forecast models did not beat the naive baseline on the holdout; "
                "treat forecasts with caution."
            )

    def classify_stage(st: StageResult) -> None:
        fs = out["forecast_summary"][
            [
                "sku",
                "model",
                "model_name",
                "forecast_daily",
                "forecast_daily_std",
                "forecast_total",
                "forecast_total_lo",
                "forecast_total_hi",
                "holdout_wape",
                "holdout_wape_naive",
                "reason",
            ]
        ].rename(columns={"reason": "forecast_reason"})
        c = classify(out["features"], cfg.classification).merge(fs, on="sku", how="left")
        plan = reorder_plan(
            c, cfg.reorder, demand_col="forecast_daily", sigma_col="forecast_daily_std"
        )
        out["plan"] = plan.merge(out["seasonality"], left_on="sku", right_index=True, how="left")
        st.rows_in = st.rows_out = len(plan)

    def decide(st: StageResult) -> None:
        d = decide_actions(out["plan"], cfg.actions, cfg.reorder)
        out["decided"] = d
        st.rows_in = st.rows_out = len(d)

    def report_stage(st: StageResult) -> None:
        report.update(build_report(out["decided"], out.get("forecast_metrics")))
        report["forecast_text"] = out.get("forecast_text", "")
        report["seasonal_items"] = out.get("seasonal_items", 0)
        st.rows_in = len(out["decided"])
        st.rows_out = 1

    fns = [ingest, validate, clean, features, forecast, classify_stage, decide, report_stage]
    try:
        for i, fn in enumerate(fns):
            run(i, fn)
    except StageError:
        for st in stages:
            if st.status == "pending":
                st.status = "skipped"
    for key in ("raw_sales", "raw_stock", "plan"):  # keep memory small
        out.pop(key, None)
    return stages, out, report


# ----------------------------------------------------------------- driver ----


def run_pipeline(
    sales: InputFile,
    stock: InputFile | None = None,
    config: PipelineConfig | None = None,
    *,
    overrides: dict[str, dict[str, str]] | None = None,
    today: pd.Timestamp | None = None,
    store: RunStore | None = None,
    previous: PipelineResult | None = None,
    use_cache: bool = True,
) -> PipelineResult:
    """Run every stage on the owner's files and log the run.

    Args:
        sales: sales export (CSV/TSV/XLSX).
        stock: optional current-stock list.
        config: thresholds and assumptions (defaults are documented in core.config).
        overrides: owner column corrections, ``{"sales": {header: field}, "stock": {...}}``.
        today: the real-world date, used only to drop future-dated rows.
        store: run history; nothing is logged when ``None``.
        previous: last good result, kept on screen if this run fails.
        use_cache: serve identical inputs from the in-memory cache.
    """
    cfg = config or PipelineConfig()
    overrides = overrides or {}
    today = (today or pd.Timestamp.today()).normalize()
    fp = fingerprint(sales, stock, cfg, overrides, today)
    started = datetime.now(UTC).isoformat(timespec="milliseconds")
    run_id = uuid.uuid4().hex[:12]
    source = sales.name + (f" + {stock.name}" if stock else "")
    t0 = time.perf_counter()

    if use_cache and fp in _CACHE:
        _CACHE.move_to_end(fp)
        cached = _CACHE[fp]
        result = replace(
            cached,
            run_id=run_id,
            started_at=started,
            source=source,  # same contents may arrive under a different file name
            reused=True,
            duration_s=round(time.perf_counter() - t0, 4),
        )
    else:
        stages, outputs, report = _run_stages(sales, stock, cfg, overrides, today)
        failed = next((s for s in stages if s.status == "failed"), None)
        status = (
            "failed" if failed else ("warning" if any(s.warnings for s in stages) else "success")
        )
        result = PipelineResult(
            run_id=run_id,
            started_at=started,
            status=status,
            stages=stages,
            outputs=outputs,
            report=report,
            fingerprint=fp,
            source=source,
            duration_s=round(time.perf_counter() - t0, 4),
            failed_stage=failed.name if failed else None,
            error=failed.error if failed else None,
            input_headers=outputs.pop("headers", {}),
        )
        if result.ok and use_cache:
            _CACHE[fp] = result
            while len(_CACHE) > _CACHE_SIZE:
                _CACHE.popitem(last=False)

    if not result.ok and previous is not None and previous.ok:
        result.outputs, result.report = previous.outputs, previous.report
        result.using_previous = True

    if store is not None:
        try:
            store.save(_run_record(result, cfg), [_stage_record(s) for s in result.stages])
        except Exception:  # history must never break the app
            log.exception("Could not save run history")
    return result


def _run_record(r: PipelineResult, cfg: PipelineConfig) -> dict[str, Any]:
    sales_stage = next((s for s in r.stages if s.name == "clean"), None)
    kpis = (
        {}
        if r.using_previous
        else {
            k: r.report.get(k)
            for k in (
                "health_score",
                "capital_blocked_dead",
                "revenue_at_risk",
                "recoverable_cash",
                "cash_for_reorders",
                "items",
            )
        }
    )
    return {
        "run_id": r.run_id,
        "started_at": r.started_at,
        "duration_s": r.duration_s,
        "status": r.status,
        "fingerprint": r.fingerprint,
        "source": r.source,
        "rows_in": sales_stage.rows_in if sales_stage else None,
        "items": None if r.using_previous else r.report.get("items"),
        "failed_stage": r.failed_stage,
        "error": r.error,
        "reused": r.reused,
        "kpis": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in kpis.items()
        },
        "config": json.loads(json.dumps(cfg.to_dict(), default=str)),
    }


def _stage_record(s: StageResult) -> dict[str, Any]:
    return {
        "name": s.name,
        "status": s.status,
        "duration_s": s.duration_s,
        "rows_in": s.rows_in,
        "rows_out": s.rows_out,
        "warnings": s.warnings,
        "error": s.error,
    }


def stage_table(result: PipelineResult) -> pd.DataFrame:
    """Stage log as a table for the tracker screen."""
    return pd.DataFrame(
        [
            {
                "stage": s.label,
                "status": s.status,
                "seconds": s.duration_s,
                "rows_in": s.rows_in,
                "rows_out": s.rows_out,
                "warnings": len(s.warnings),
                "message": s.error
                or ("; ".join(s.warnings[:2]) + (" ..." if len(s.warnings) > 2 else "")),
            }
            for s in result.stages
        ]
    )


def clear_cache() -> None:
    """Forget cached results (used by tests and the 'Run again' button)."""
    _CACHE.clear()
