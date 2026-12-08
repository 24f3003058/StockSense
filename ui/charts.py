"""Plotly chart builders with one consistent, accessible style.

Palette: validated reference categorical slots (blue, orange) and a one-hue
blue sequential ramp; recessive grid; 2px lines; rounded bar ends; values
labelled directly; no dual axes. Charts receive numbers computed in ``core``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.formatting import inr

SERIES_1 = "#257de0"  # blue: history / single-series bars
SERIES_2 = "#f47230"  # orange: forecast
BAND = "rgba(244,114,48,0.16)"  # forecast interval, same hue as the forecast line
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _base(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=8, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=13),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_2))
    return fig


def hbar_money(
    labels: list[str], values: list[float], note: list[str] | None = None, height: int = 220
) -> go.Figure:
    """Single-series horizontal bars of rupee amounts, labelled at the bar end."""
    text = [inr(v) for v in values]
    hover = [
        f"{lab}: {t}" + (f"<br>{n}" if note else "")
        for lab, t, n in zip(labels, text, note or [""] * len(labels))
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=SERIES_1, cornerradius=4),
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertext=hover,
            hoverinfo="text",
            textfont=dict(color=INK),
        )
    )
    fig = _base(fig, height)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showticklabels=False, range=[0, max(values + [1]) * 1.28])
    return fig


def abc_xyz_heatmap(counts: pd.DataFrame, values: pd.DataFrame) -> go.Figure:
    """3x3 grid of item counts (sequential blue), with stock value in the hover."""
    z = counts.to_numpy(dtype=float)
    vmax = max(z.max(), 1)
    text = [[f"{int(c)}" for c in row] for row in z]
    hover = [
        [
            f"{a}{x}: {int(counts.loc[a, x])} items, stock {inr(values.loc[a, x])}"
            for x in counts.columns
        ]
        for a in counts.index
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"{x}" for x in counts.columns],
            y=[f"{a}" for a in counts.index],
            colorscale=[[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)],
            zmin=0,
            zmax=vmax,
            text=text,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_traces(textfont=dict(size=16))
    fig = _base(fig, 260)
    fig.update_yaxes(
        autorange="reversed",
        title=dict(text="ABC (revenue)", font=dict(color=INK_2)),
        gridcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(side="top", title=dict(text="XYZ (predictability)", font=dict(color=INK_2)))
    return fig


def history_forecast(
    hist: pd.Series, fc: pd.DataFrame, title_units: str = "units / week", height: int = 330
) -> go.Figure:
    """Weekly history (blue) and forecast (orange) with its interval band and a legend."""
    fig = go.Figure()
    if len(fc):
        x_band = list(fc["week_end"]) + list(fc["week_end"])[::-1]
        y_band = list(fc["hi"]) + list(fc["lo"])[::-1]
        fig.add_trace(
            go.Scatter(
                x=x_band,
                y=y_band,
                fill="toself",
                fillcolor=BAND,
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                name="80% forecast range",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist.values,
            mode="lines",
            name="Sold",
            line=dict(color=SERIES_1, width=2),
            hovertemplate="Week to %{x|%d %b %Y}: %{y:.0f} sold<extra></extra>",
        )
    )
    if len(fc):
        # Join the forecast to the last actual week so the line is continuous.
        fx = [hist.index[-1]] + list(fc["week_end"]) if len(hist) else list(fc["week_end"])
        fy = [hist.values[-1]] + list(fc["forecast"]) if len(hist) else list(fc["forecast"])
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=fy,
                mode="lines",
                name="Forecast",
                line=dict(color=SERIES_2, width=2, dash="dash"),
                customdata=np.column_stack([[np.nan] + list(fc["lo"]), [np.nan] + list(fc["hi"])])
                if len(hist)
                else np.column_stack([fc["lo"], fc["hi"]]),
                hovertemplate=(
                    "Week to %{x|%d %b %Y}: %{y:.1f} expected "
                    "(range %{customdata[0]:.0f}-%{customdata[1]:.0f})<extra></extra>"
                ),
            )
        )
    fig = _base(fig, height)
    fig.update_layout(
        showlegend=True,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK_2)),
    )
    fig.update_yaxes(title=dict(text=title_units, font=dict(color=INK_2)), rangemode="tozero")
    return fig
