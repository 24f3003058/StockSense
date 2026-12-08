"""Shared UI helpers: theme CSS, page header, data-status card, running the pipeline.

The UI never computes business numbers; it only calls ``core`` and displays.
Anything that came from an uploaded file is shown through Streamlit widgets
or escaped before it goes into HTML, so file contents cannot inject markup.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import PipelineConfig
from core.export import action_plan_csv, action_plan_xlsx
from core.formatting import inr
from core.history import RunStore
from core.pipeline import InputFile, PipelineResult, load_demo_inputs, run_pipeline

ASSETS = Path(__file__).resolve().parents[1] / "assets"

CSS = """
<style>
  .block-container {padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1280px;}
  h1, h2, h3, h4 {letter-spacing: -0.01em;}
  /* Cards: bordered containers get a white surface and a soft shadow. */
  [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
      background: #FFFFFF; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);}
  [data-testid="stMetric"] {background: #FFFFFF;}
  /* Captions: Streamlit's default grey is ~4.0:1 on this background; #52606D is 6.0:1 (AA). */
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
      color: #52606D !important; opacity: 1 !important;}
  [data-testid="stMetricValue"] {font-size: 1.75rem; font-weight: 650;}
  [data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #52606D;}
  /* Page header */
  .ss-header {display: flex; justify-content: space-between; align-items: flex-end;
              gap: 16px; flex-wrap: wrap; margin: 0.2rem 0 0.9rem 0;}
  .ss-header h1 {font-size: 1.7rem; margin: 0; padding: 0; line-height: 1.2;}
  .ss-header p {margin: 0.25rem 0 0 0; color: #52606D; font-size: 0.95rem;}
  .ss-chip {display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
            border-radius: 999px; font-size: 0.8rem; border: 1px solid #DCE3DE;
            background: #FFFFFF; color: #3E4C59; white-space: nowrap;}
  .ss-chip.demo {background: #FFF7ED; border-color: #FDBA74; color: #9A3412;}
  .ss-chip.own {background: #ECFDF5; border-color: #6EE7B7; color: #065F46;}
  .ss-section {font-size: 1.02rem; font-weight: 650; margin: 0 0 0.1rem 0;}
  .ss-sub {color: #52606D; font-size: 0.85rem; margin: 0 0 0.6rem 0;}
  /* Pipeline stage strip */
  .ss-stages {display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 8px;
              margin: 0.2rem 0 0.6rem 0;}
  @media (max-width: 900px) {.ss-stages {grid-template-columns: repeat(2, minmax(0, 1fr));}}
  .ss-stage {border-radius: 10px; padding: 10px; background: #FFFFFF; border: 1px solid #DCE3DE;}
  .ss-stage .n {font-size: 0.7rem; color: #52606D; text-transform: uppercase;
                letter-spacing: 0.05em;}
  .ss-stage .t {font-weight: 600; font-size: 0.88rem; margin: 3px 0; line-height: 1.25;}
  .ss-stage .m {font-size: 0.76rem; color: #52606D;}
  .ss-ok {border-top: 4px solid #15803D;}
  .ss-warning {border-top: 4px solid #D97706;}
  .ss-failed {border-top: 4px solid #B91C1C; background: #FEF2F2;}
  .ss-skipped {border-top: 4px solid #9AA5B1; opacity: 0.6;}
  /* Sidebar data card */
  [data-testid="stSidebar"] p.ss-side-k {font-size: 0.7rem !important; color: #52606D;
              text-transform: uppercase; letter-spacing: 0.06em; margin: 0 !important;}
  [data-testid="stSidebar"] p.ss-side-v {font-size: 0.9rem !important; font-weight: 600;
              margin: 0 0 0.45rem 0 !important; word-break: break-word;}
</style>
"""

STATUS_ICON = {"ok": "✅", "warning": "⚠️", "failed": "❌", "skipped": "⏭️", "pending": "…"}
STATUS_WORD = {
    "ok": "Done",
    "warning": "Done, with notes",
    "failed": "Failed",
    "skipped": "Not run",
    "pending": "Waiting",
    "success": "Success",
}


def apply_theme() -> None:
    """Inject the small custom stylesheet (static, no user data) and the logo."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")


@st.cache_resource
def get_store() -> RunStore:
    """One run-history store per server process."""
    return RunStore()


def current_config() -> PipelineConfig:
    return st.session_state.get("config") or PipelineConfig()


# ------------------------------------------------------------- running ----


def run_and_remember(
    sales: InputFile, stock: InputFile | None, demo: bool, use_cache: bool = True
) -> PipelineResult:
    """Run the pipeline, keep the last good result, and log the run."""
    previous = st.session_state.get("last_good")
    if st.session_state.get("inputs") and st.session_state["inputs"][0] != sales:
        st.session_state["overrides"] = {}  # a new file starts with automatic mapping
    result = run_pipeline(
        sales,
        stock,
        current_config(),
        overrides=st.session_state.get("overrides"),
        store=get_store(),
        previous=previous,
        use_cache=use_cache,
    )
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


def ensure_result() -> PipelineResult:
    """Make sure there is something to show: run the demo on first visit."""
    if "result" not in st.session_state:
        sales, stock = load_demo_inputs()
        run_and_remember(sales, stock, demo=True)
    return st.session_state["result"]


def no_results_yet(result: PipelineResult) -> bool:
    """Show a friendly note when there is nothing to display; True if the page should stop."""
    if result.outputs.get("decided") is None:
        st.warning(
            "No results yet: the last run stopped early. See the Pipeline page for why, "
            "or fix the columns on the Data page."
        )
        return True
    if not result.ok and result.using_previous:
        st.info(f"The last run stopped at '{result.failed_stage}'. Showing your previous results.")
    return False


# -------------------------------------------------------------- layout ----


def page_header(title: str, subtitle: str) -> None:
    """Title, one-line purpose, and a chip saying whose data is shown."""
    result = st.session_state.get("result")
    if st.session_state.get("is_demo", True):
        chip = '<span class="ss-chip demo">● Demo shop · synthetic data</span>'
    else:
        name = html.escape(result.source if result else "your files")
        chip = f'<span class="ss-chip own">● Your data · {name}</span>'
    rep = result.report if result else {}
    if rep.get("as_of"):
        as_of = pd.Timestamp(rep["as_of"]).strftime("%d %b %Y")
        chip += f' <span class="ss-chip">Data up to {as_of} · {rep.get("items", 0)} products</span>'
    st.markdown(
        f'<div class="ss-header"><div><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div><div>{chip}</div></div>",
        unsafe_allow_html=True,
    )


def section(title: str, sub: str = "") -> None:
    """Card section title with an optional one-line explanation."""
    st.markdown(
        f'<p class="ss-section">{html.escape(title)}</p>'
        + (f'<p class="ss-sub">{html.escape(sub)}</p>' if sub else ""),
        unsafe_allow_html=True,
    )


def sidebar_status(data_page: object) -> None:
    """Compact 'Your data' card: what is loaded, and the quick actions.

    ``data_page`` is the st.Page of the Data screen (for the upload link).
    """
    result = st.session_state.get("result")
    with st.sidebar:
        st.markdown("**Your data**")
        with st.container(border=True):
            if result is None:
                st.caption("Nothing loaded yet.")
            else:
                demo = st.session_state.get("is_demo", True)
                rep = result.report or {}
                src = "Demo shop (synthetic)" if demo else result.source
                rows = [
                    ("Source", src),
                    (
                        "Data up to",
                        pd.Timestamp(rep["as_of"]).strftime("%d %b %Y")
                        if rep.get("as_of")
                        else "-",
                    ),
                    ("Products", f"{rep.get('items', 0):,}"),
                    ("Last run", STATUS_WORD.get(result.status, result.status)),
                ]
                st.markdown(
                    "".join(
                        f'<p class="ss-side-k">{html.escape(k)}</p>'
                        f'<p class="ss-side-v">{html.escape(str(v))}</p>'
                        for k, v in rows
                    ),
                    unsafe_allow_html=True,
                )
                if not rep.get("stock_known", True):
                    st.caption("No stock list: stock figures are not calculated.")
                elif rep.get("health_score") is not None:
                    st.progress(
                        min(max(rep["health_score"] / 100, 0.0), 1.0),
                        text=f"Inventory health {rep['health_score']:.0f}/100",
                    )
        st.page_link(data_page, label="Upload your own files", icon="⬆️")
        if not st.session_state.get("is_demo", True):
            if st.button("Back to the demo shop", width="stretch"):
                sales, stock = load_demo_inputs()
                run_and_remember(sales, stock, demo=True)
                st.rerun()
        st.caption(
            "Files stay in this session. Nothing is sent anywhere and nothing is "
            "ordered or messaged automatically."
        )


def stage_cards_html(result: PipelineResult) -> str:
    """Stage strip for the tracker. Only stage names, statuses and numbers go into HTML."""
    cards = []
    for i, s in enumerate(result.stages, 1):
        rows = f"{s.rows_out:,} rows" if s.rows_out is not None else "&nbsp;"
        cards.append(
            f'<div class="ss-stage ss-{html.escape(s.status)}">'
            f'<div class="n">Step {i}</div>'
            f'<div class="t">{STATUS_ICON.get(s.status, "")} {html.escape(s.label)}</div>'
            f'<div class="m">{s.duration_s:.2f}s · {rows}</div></div>'
        )
    return '<div class="ss-stages">' + "".join(cards) + "</div>"


def chart(fig: object, table: pd.DataFrame, alt: str) -> None:
    """A chart plus the same numbers as a table, for screen readers and keyboard users.

    ``alt`` is a one-sentence text summary shown under the chart's table toggle.
    """
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with st.expander("Show this chart as a table"):
        st.caption(alt)
        st.dataframe(table, hide_index=True, width="stretch")


def money(v: float) -> str:
    """Rupees for tables; a dash for zero/missing."""
    return inr(v) if v else "-"


@st.cache_data(max_entries=6, show_spinner=False)
def export_files(
    fingerprint: str, synthetic: bool, _result: PipelineResult, _config: PipelineConfig
) -> tuple[bytes, bytes]:
    """Excel and CSV action plan, built once per run (keyed by the run fingerprint)."""
    d = _result.outputs["decided"]
    return (action_plan_xlsx(d, _result.report, _config, synthetic=synthetic), action_plan_csv(d))
