"""Run history in SQLite (via SQLAlchemy Core).

Two tables: ``runs`` (one row per pipeline run: status, timing, input
fingerprint, headline KPIs, config) and ``stages`` (one row per stage per
run). Only summaries and JSON are stored, never pickled objects, and all
queries are parameterised.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    desc,
    insert,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

DEFAULT_DB = "stocksense_runs.db"

_meta = MetaData()

runs_table = Table(
    "runs",
    _meta,
    Column("run_id", String(40), primary_key=True),
    Column("started_at", String(32), nullable=False),
    Column("duration_s", Float),
    Column("status", String(16), nullable=False),
    Column("fingerprint", String(64), index=True),
    Column("source", Text),
    Column("rows_in", Integer),
    Column("items", Integer),
    Column("failed_stage", String(32)),
    Column("error", Text),
    Column("reused", Integer, default=0),
    Column("kpis_json", Text),
    Column("config_json", Text),
)

stages_table = Table(
    "stages",
    _meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(40), ForeignKey("runs.run_id"), index=True),
    Column("position", Integer),
    Column("name", String(32)),
    Column("status", String(16)),
    Column("duration_s", Float),
    Column("rows_in", Integer),
    Column("rows_out", Integer),
    Column("warnings_json", Text),
    Column("error", Text),
)


def default_db_path() -> str:
    """``STOCKSENSE_DB_PATH`` if set, else ``./stocksense_runs.db``."""
    return os.environ.get("STOCKSENSE_DB_PATH") or DEFAULT_DB


class RunStore:
    """Append-only log of pipeline runs."""

    def __init__(self, path: str | Path | None = None, engine: Engine | None = None) -> None:
        if engine is None:
            target = str(path or default_db_path())
            if target == ":memory:":  # one shared connection, or each would see an empty DB
                engine = create_engine(
                    "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
                )
            else:
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                engine = create_engine(
                    f"sqlite:///{target}", connect_args={"check_same_thread": False}
                )
        self.engine = engine
        _meta.create_all(self.engine)

    def save(self, run: dict[str, Any], stages: list[dict[str, Any]]) -> None:
        """Insert one run and its stages in a single transaction."""
        with self.engine.begin() as conn:
            conn.execute(
                insert(runs_table).values(
                    run_id=run["run_id"],
                    started_at=run["started_at"],
                    duration_s=run.get("duration_s"),
                    status=run["status"],
                    fingerprint=run.get("fingerprint"),
                    source=run.get("source"),
                    rows_in=run.get("rows_in"),
                    items=run.get("items"),
                    failed_stage=run.get("failed_stage"),
                    error=run.get("error"),
                    reused=int(bool(run.get("reused"))),
                    kpis_json=json.dumps(run.get("kpis") or {}),
                    config_json=json.dumps(run.get("config") or {}),
                )
            )
            for i, s in enumerate(stages):
                conn.execute(
                    insert(stages_table).values(
                        run_id=run["run_id"],
                        position=i,
                        name=s["name"],
                        status=s["status"],
                        duration_s=s.get("duration_s"),
                        rows_in=s.get("rows_in"),
                        rows_out=s.get("rows_out"),
                        warnings_json=json.dumps(s.get("warnings") or []),
                        error=s.get("error"),
                    )
                )

    def recent_runs(self, limit: int = 20) -> pd.DataFrame:
        """Most recent runs first, with headline KPIs unpacked."""
        q = select(runs_table).order_by(desc(runs_table.c.started_at)).limit(int(limit))
        with self.engine.connect() as conn:
            rows = [dict(r._mapping) for r in conn.execute(q)]
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        kpis = df["kpis_json"].map(lambda s: json.loads(s or "{}"))
        for key in ("health_score", "capital_blocked_dead", "revenue_at_risk", "recoverable_cash"):
            df[key] = kpis.map(lambda k, key=key: k.get(key))
        return df.drop(columns=["kpis_json", "config_json"])

    def stages(self, run_id: str) -> pd.DataFrame:
        """Stages of one run in order."""
        q = (
            select(stages_table)
            .where(stages_table.c.run_id == run_id)
            .order_by(stages_table.c.position)
        )
        with self.engine.connect() as conn:
            df = pd.DataFrame([dict(r._mapping) for r in conn.execute(q)])
        if not df.empty:
            df["warnings"] = df["warnings_json"].map(lambda s: json.loads(s or "[]"))
            df = df.drop(columns=["warnings_json"])
        return df

    def last_good(self) -> dict[str, Any] | None:
        """The most recent successful run (summary only)."""
        q = (
            select(runs_table)
            .where(runs_table.c.status != "failed")
            .order_by(desc(runs_table.c.started_at))
            .limit(1)
        )
        with self.engine.connect() as conn:
            row = conn.execute(q).first()
        if row is None:
            return None
        out = dict(row._mapping)
        out["kpis"] = json.loads(out.pop("kpis_json") or "{}")
        out["config"] = json.loads(out.pop("config_json") or "{}")
        return out
