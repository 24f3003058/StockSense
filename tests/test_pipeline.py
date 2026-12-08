"""Tests for pipeline orchestration, run history, the money report and the UI shell."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from core.config import ClassificationConfig, PipelineConfig
from core.history import RunStore
from core.pipeline import (
    STAGES,
    InputFile,
    clear_cache,
    load_demo_inputs,
    run_pipeline,
    stage_table,
)
from core.report import health_score

TODAY = pd.Timestamp("2026-12-01")


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_cache()
    yield
    clear_cache()


@pytest.fixture(scope="module")
def demo_result():
    clear_cache()
    sales, stock = load_demo_inputs()
    return run_pipeline(sales, stock, today=TODAY, use_cache=False)


# ------------------------------------------------------------ happy path ----


def test_all_stages_run_in_order(demo_result) -> None:
    r = demo_result
    assert [s.name for s in r.stages] == list(STAGES)
    assert r.ok and all(s.status in ("ok", "warning") for s in r.stages)
    assert all(s.duration_s >= 0 for s in r.stages)
    clean = r.stages[2]
    assert clean.rows_in > clean.rows_out > 20_000  # duplicates/blank dates removed
    assert r.stages[3].rows_out == 150


def test_outputs_and_report(demo_result) -> None:
    d = demo_result.outputs["decided"]
    assert len(d) == 150 and d["action"].notna().all()
    assert {"forecast_daily", "model", "seasonal", "stockout_prob"} <= set(d.columns)
    rep = demo_result.report
    assert rep["capital_blocked_dead"] == pytest.approx(
        d.loc[d["health"].astype(str) == "Dead", "stock_value_cost"].sum()
    )
    assert rep["revenue_at_risk"] == pytest.approx(
        d.loc[d["action"] == "Reorder", "impact_value"].sum()
    )
    assert 0 <= rep["health_score"] <= 100
    assert "held back" in rep["forecast_text"]
    assert sum(v["items"] for v in rep["by_action"].values()) == 150


def test_stage_table(demo_result) -> None:
    t = stage_table(demo_result)
    assert list(t.columns) == [
        "stage",
        "status",
        "seconds",
        "rows_in",
        "rows_out",
        "warnings",
        "message",
    ]
    assert len(t) == len(STAGES)


def test_deterministic_and_cached() -> None:
    sales, stock = load_demo_inputs()
    a = run_pipeline(sales, stock, today=TODAY)
    b = run_pipeline(sales, stock, today=TODAY)
    assert b.reused and not a.reused and a.fingerprint == b.fingerprint
    assert a.run_id != b.run_id
    clear_cache()
    c = run_pipeline(sales, stock, today=TODAY)
    assert not c.reused
    pd.testing.assert_frame_equal(
        a.outputs["decided"][["sku", "action", "impact_value"]],
        c.outputs["decided"][["sku", "action", "impact_value"]],
    )


def test_config_changes_fingerprint() -> None:
    sales, stock = load_demo_inputs()
    a = run_pipeline(sales, stock, today=TODAY)
    cfg = PipelineConfig(classification=ClassificationConfig(dead_after_days=60))
    b = run_pipeline(sales, stock, cfg, today=TODAY)
    assert a.fingerprint != b.fingerprint and not b.reused
    assert b.report["by_health"]["Dead"]["items"] >= a.report["by_health"]["Dead"]["items"]


def test_sales_only_file_works() -> None:
    sales, _ = load_demo_inputs()
    r = run_pipeline(sales, None, today=TODAY)
    assert r.ok
    assert any("No stock" in w for w in r.warnings)
    # Stock is unknown, not zero: no stock-based figure is invented.
    rep, d = r.report, r.outputs["decided"]
    assert rep["stock_known"] is False
    for k in (
        "capital_blocked_dead",
        "revenue_at_risk",
        "recoverable_cash",
        "cash_for_reorders",
        "health_score",
        "items_at_risk",
    ):
        assert rep[k] is None, k
    assert not d["action"].isin(["Reorder", "Discount", "Bundle", "Liquidate"]).any()
    assert d["stockout_prob"].isna().all() and d["suggested_order_qty"].isna().all()
    check = d[d["action"] == "Check stock"]
    assert len(check) > 50
    assert check["reason"].str.contains("Keep at least").all()
    assert (d.loc[d["health"] == "Dead", "action"] == "Stop buying").all()
    # The workbook says what is missing instead of showing Rs 0.
    from openpyxl import load_workbook

    from core.config import PipelineConfig
    from core.export import action_plan_xlsx

    wb = load_workbook(io.BytesIO(action_plan_xlsx(d, rep, PipelineConfig())))
    assert "Needs a stock list" in [c.value for c in wb["Summary"]["B"]]


def test_stock_list_missing_an_item_counts_it_as_zero() -> None:
    """With a stock list, a sold item missing from it is known stock 0 (as warned)."""
    sales, stock = load_demo_inputs()
    lines = stock.data.decode("utf-8-sig").splitlines()
    header_at = next(i for i, ln in enumerate(lines) if "," in ln and not ln.startswith('"'))
    trimmed = "\n".join(lines[: header_at + 1] + lines[header_at + 2 :])
    r = run_pipeline(sales, InputFile("stock.csv", trimmed.encode()), today=TODAY)
    assert r.ok and r.report["stock_known"] is True
    assert r.outputs["decided"]["stock_known"].all()


def test_xlsx_input() -> None:
    df = pd.DataFrame(
        {
            "Date": ["01-11-2026", "02-11-2026"] * 30,
            "Item": ["Socks", "Cap"] * 30,
            "Qty": [2, 1] * 30,
        }
    )
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    r = run_pipeline(InputFile("sales.xlsx", buf.getvalue()), today=TODAY)
    assert r.ok and r.report["items"] == 2


# --------------------------------------------------------------- failures ----


@pytest.mark.parametrize(
    "name,data,stage,words",
    [
        ("sales.exe", b"x", "ingest", "type"),
        ("sales.csv", b"", "ingest", "empty"),
        ("sales.csv", b"foo,bar\n1,2\n", "validate", "no column"),
        ("sales.csv", b"Date,Item,Qty\nhello,A,1\nworld,B,2\n", "validate", "dates"),
        ("sales.csv", b"Date,Item,Qty\n01-11-2026,A,-1\n02-11-2026,B,0\n", "clean", "usable"),
    ],
)
def test_failures_name_the_stage(name: str, data: bytes, stage: str, words: str) -> None:
    r = run_pipeline(InputFile(name, data), today=TODAY)
    assert not r.ok and r.failed_stage == stage
    assert words in r.error.lower()
    names = [s.name for s in r.stages]
    after = names[names.index(stage) + 1 :]
    assert all(s.status == "skipped" for s in r.stages if s.name in after)


def test_failed_run_keeps_last_good(demo_result) -> None:
    bad = run_pipeline(InputFile("x.csv", b"foo\n1\n"), today=TODAY, previous=demo_result)
    assert not bad.ok and bad.using_previous
    assert bad.outputs["decided"] is demo_result.outputs["decided"]


def test_unexpected_error_is_contained(monkeypatch) -> None:
    import core.pipeline as p

    def boom(*a, **k):
        raise ZeroDivisionError("internal detail")

    monkeypatch.setattr(p, "decide_actions", boom)
    sales, stock = load_demo_inputs()
    r = run_pipeline(sales, stock, today=TODAY, use_cache=False)
    assert r.failed_stage == "decide" and "internal detail" not in r.error
    assert "ZeroDivisionError" in r.error and r.stages[-1].status == "skipped"


def test_single_product_file() -> None:
    rows = "\n".join(f"{d:02d}-11-2026,Socks,{1 + d % 3}" for d in range(1, 29))
    r = run_pipeline(InputFile("s.csv", ("Date,Item,Qty\n" + rows).encode()), today=TODAY)
    assert r.ok and r.report["items"] == 1


# ---------------------------------------------------------------- history ----


def test_history_logs_every_run(demo_result) -> None:
    store = RunStore(":memory:")
    sales, stock = load_demo_inputs()
    run_pipeline(sales, stock, today=TODAY, store=store)
    run_pipeline(sales, stock, today=TODAY, store=store)  # cached
    run_pipeline(InputFile("x.csv", b"foo\n1\n"), today=TODAY, store=store)
    runs = store.recent_runs()
    assert len(runs) == 3
    assert set(runs["status"]) == {"warning", "failed"}
    assert runs["reused"].sum() == 1
    failed = runs[runs["status"] == "failed"].iloc[0]
    assert failed["failed_stage"] == "validate"
    st = store.stages(failed["run_id"])
    assert list(st["name"]) == list(STAGES) and st["error"].notna().sum() == 1
    good = store.last_good()
    assert good is not None and good["kpis"]["health_score"] == demo_result.report["health_score"]


def test_history_file_persists(tmp_path) -> None:
    path = tmp_path / "runs.db"
    sales, stock = load_demo_inputs()
    run_pipeline(sales, stock, today=TODAY, store=RunStore(path))
    assert len(RunStore(path).recent_runs()) == 1


def test_history_failure_never_breaks_run(monkeypatch) -> None:
    store = RunStore(":memory:")
    monkeypatch.setattr(store, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    sales, stock = load_demo_inputs()
    assert run_pipeline(sales, stock, today=TODAY, store=store).ok


# ----------------------------------------------------------------- report ----


def test_health_score_bounds_and_components() -> None:
    base = pd.DataFrame(
        {
            "health": ["Fast", "Dead"],
            "stock_value_cost": [100.0, 0.0],
            "revenue_window": [1000.0, 0.0],
            "stockout_prob": [0.1, 0.0],
        }
    )
    assert health_score(base)[0] == 100.0
    worst = base.assign(health=["Dead", "Dead"], stockout_prob=[0.9, 0.9])
    assert health_score(worst)[0] == 0.0
    half = base.assign(stock_value_cost=[50.0, 50.0])
    score, parts = health_score(half)
    assert parts["moving_stock_share"] == 0.5 and score == pytest.approx(100 * (0.6 * 0.5 + 0.4))
    assert np.isfinite(health_score(base.assign(stock_value_cost=0.0, revenue_window=0.0))[0])
