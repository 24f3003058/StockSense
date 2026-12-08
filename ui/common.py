"""Shared UI helpers: theme CSS, run-history store, running the pipeline.

The UI never computes business numbers; it only calls ``core`` and displays.
Anything that came from an uploaded file is shown through Streamlit widgets
(not raw HTML), so file contents cannot inject markup.
"""

from __future__ import annotations

import html

import streamlit as st

from core.config import PipelineConfig
from core.export import action_plan_csv, action_plan_xlsx
from core.history import RunStore
from core.pipeline import InputFile, PipelineResult, load_demo_inputs, run_pipeline

CSS = """
<style>
  .block-container {padding-top: 1.6rem; max-width: 1250px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .ss-brand {font-size: 1.35rem; font-weight: 700; color: #0F766E; margin-bottom: 0;}
  .ss-tag {color: #52606D; font-size: 0.9rem; margin-top: 0;}
  .ss-stages {display: flex; gap: 6px; flex-wrap: wrap; margin: 0.4rem 0 1rem 0;}
  .ss-stage {flex: 1 1 110px; border-radius: 10px; padding: 10px 10px 8px 10px;
             background: #FFFFFF; border: 1px solid #D9E2DC; min-width: 110px;}
  .ss-stage .n {font-size: 0.72rem; color: #52606D; text-transform: uppercase;
                letter-spacing: 0.04em;}
  .ss-stage .t {font-weight: 600; font-size: 0.92rem; margin: 2px 0;}
  .ss-stage .m {font-size: 0.78rem; color: #52606D;}
  .ss-ok {border-top: 4px solid #15803D;}
  .ss-warning {border-top: 4px solid #D97706;}
  .ss-failed {border-top: 4px solid #B91C1C; background: #FEF2F2;}
  .ss-skipped {border-top: 4px solid #9AA5B1; opacity: 0.6;}
  .ss-pill {display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 0.75rem;
            font-weight: 600; color: white;}
  .ss-synthetic {background: #FFF7ED; border: 1px solid #FDBA74; border-radius: 8px;
                 padding: 6px 10px; font-size: 0.85rem; color: #9A3412;}
</style>
"""

STATUS_ICON = {"ok": "✅", "warning": "⚠️", "failed": "❌", "skipped": "⏭️", "pending": "…"}


def apply_theme() -> None:
    """Inject the small custom stylesheet (static, no user data)."""
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_store() -> RunStore:
    """One run-history store per server process."""
    return RunStore()


def current_config() -> PipelineConfig:
    return st.session_state.get("config") or PipelineConfig()


def run_and_remember(sales: InputFile, stock: InputFile | None, demo: bool,
                     use_cache: bool = True) -> PipelineResult:
    """Run the pipeline, keep the last good result, and log the run."""
    previous = st.session_state.get("last_good")
    if st.session_state.get("inputs") and st.session_state["inputs"][0] != sales:
        st.session_state["overrides"] = {}  # a new file starts with automatic mapping
    result = run_pipeline(sales, stock, current_config(),
                          overrides=st.session_state.get("overrides"),
                          store=get_store(), previous=previous, use_cache=use_cache)
    st.session_state["inputs"] = (sales, stock)
    st.session_state["result"] = result
    st.session_state["is_demo"] = demo
    if result.ok:
        st.session_state["last_good"] = result
    return result


def rerun_current() -> PipelineResult:
    """Run again on the files already loaded (after a setting or mapping change)."""
    sales, stock = st.session_state.get("inputs") or load_demo_inputs()
    return run_and_remember(sales, stock, demo=st.session_state.get("is_demo", True))


def no_results_yet(result: PipelineResult) -> bool:
    """Show a friendly note when there is nothing to display; True if the page should stop."""
    if result.outputs.get("decided") is None:
        st.warning("No results yet: the last run stopped early. Open the Pipeline screen to see "
                   "why, or fix the columns on the Data screen.")
        return True
    if not result.ok and result.using_previous:
        st.info(f"The last run stopped at '{result.failed_stage}'. Showing your previous results.")
    return False


def ensure_result() -> PipelineResult:
    """Make sure there is something to show: run the demo on first visit."""
    if "result" not in st.session_state:
        sales, stock = load_demo_inputs()
        run_and_remember(sales, stock, demo=True)
    return st.session_state["result"]


def stage_cards_html(result: PipelineResult) -> str:
    """Stage strip for the tracker. Only stage names, statuses and numbers go into HTML."""
    cards = []
    for i, s in enumerate(result.stages, 1):
        rows = f"{s.rows_out:,} rows" if s.rows_out is not None else "&nbsp;"
        cards.append(
            f'<div class="ss-stage ss-{html.escape(s.status)}">'
            f'<div class="n">{i}. {html.escape(s.name)}</div>'
            f'<div class="t">{STATUS_ICON.get(s.status, "")} {html.escape(s.label)}</div>'
            f'<div class="m">{s.duration_s:.2f}s · {rows}</div></div>')
    return '<div class="ss-stages">' + "".join(cards) + "</div>"


def synthetic_banner() -> None:
    if st.session_state.get("is_demo", True):
        st.markdown('<div class="ss-synthetic">Showing the SYNTHETIC demo shop (made-up data). '
                    'Upload your own files from the sidebar.</div>', unsafe_allow_html=True)


@st.cache_data(max_entries=6, show_spinner=False)
def export_files(fingerprint: str, synthetic: bool, _result: PipelineResult,
                 _config: PipelineConfig) -> tuple[bytes, bytes]:
    """Excel and CSV action plan, built once per run (keyed by the run fingerprint)."""
    d = _result.outputs["decided"]
    return (action_plan_xlsx(d, _result.report, _config, synthetic=synthetic),
            action_plan_csv(d))
