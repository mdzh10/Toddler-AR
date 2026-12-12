"""Interactive figures (Plotly) for the segmentation results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .groups import COLORS, GROUPS, LABELS, NOT_CLASSIFIED, NOT_CLASSIFIED_COLOR
from .readers import Recording
from .summary import STEP, UNCERTAIN

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
EPOCH = pd.Timestamp("2000-01-01")  # time axis origin when the clock time is unknown
TEXT_ON = {"CARRIED": "#ffffff", "SED": "#0b0b0b", "LPA": "#0b0b0b", "MVPA": "#ffffff", NOT_CLASSIFIED: "#0b0b0b"}


def _axis_time(seconds, start: pd.Timestamp | None):
    base = start if start is not None else EPOCH
    return base + pd.to_timedelta(np.asarray(seconds, dtype=float), unit="s")


def _clock(seconds: float, start: pd.Timestamp | None) -> str:
    if start is not None:
        return (start + pd.Timedelta(seconds=float(seconds))).strftime("%H:%M:%S")
    total = int(round(seconds))
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _envelope(values: np.ndarray, rate: float, buckets: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Min/max per bucket, so peaks stay visible after downsampling for display."""
    n = len(values)
    size = max(1, int(np.ceil(n / buckets)))
    if size == 1:
        return np.arange(n) / rate, values
    m = n // size
    blocks = values[: m * size].reshape(m, size)
    lo, hi = blocks.min(1), blocks.max(1)
    t = (np.arange(m) * size + size / 2) / rate
    tt = np.repeat(t, 2)
    vv = np.empty(2 * m)
    vv[0::2], vv[1::2] = lo, hi
    return tt, vv


def _not_classified_intervals(predictions: pd.DataFrame, total_seconds: float) -> list[tuple[float, float]]:
    """Intervals without a prediction (data gaps and the first/last 2.5 s of each stretch)."""
    t = predictions["time_s"].to_numpy()
    covered_start, covered_end = t - STEP / 2, t + STEP / 2
    gaps, cursor = [], 0.0
    breaks = np.r_[True, np.abs(np.diff(t) - STEP) > 1e-6]
    starts = covered_start[breaks]
    ends = np.r_[covered_end[np.flatnonzero(breaks)[1:] - 1], covered_end[-1]] if len(t) else np.array([])
    for a, b in zip(starts, ends):
        if a - cursor > 1e-6:
            gaps.append((cursor, a))
        cursor = b
    if total_seconds - cursor > 1e-6:
        gaps.append((cursor, total_seconds))
    return gaps


def _style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=AXIS, font=dict(family=FONT, size=12, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2),
                    itemclick="toggle", itemdoubleclick="toggleothers"),
        margin=dict(l=70, r=20, t=40, b=50),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, gridwidth=1, linecolor=AXIS, tickfont=dict(color=INK_2),
                     title_font=dict(color=INK_2), zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=1, linecolor=AXIS, tickfont=dict(color=INK_2),
                     title_font=dict(color=INK_2), zeroline=False)
    return fig


def segmented_signal(recording: Recording, predictions: pd.DataFrame, bout_table: pd.DataFrame,
                     signal: str = "magnitude", height: int = 620, truth: np.ndarray | None = None) -> go.Figure:
    """Activity-group timeline, the acceleration with group shading, and model certainty.

    With truth (the reference group of each prediction, None where there is none), the timeline shows
    the reference groups above the predicted ones.
    """
    start = recording.start_time
    total = recording.duration_seconds
    lane = "group" if truth is None else "Predicted"
    top = [0.1, 0.62, 0.28] if truth is None else [0.16, 0.58, 0.26]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=top)
    gaps = _not_classified_intervals(predictions, total)

    # Row 1: one colored bar per bout.
    for group in GROUPS + [NOT_CLASSIFIED]:
        if group == NOT_CLASSIFIED:
            if not gaps:
                continue
            a = np.array([g[0] for g in gaps]); b = np.array([g[1] for g in gaps])
            hover = [f"<b>Not classified</b><br>{_clock(x, start)}–{_clock(y, start)} ({y - x:.1f} s)<br>"
                     "No data, or the first/last 2.5 s of a stretch" for x, y in zip(a, b)]
            color = NOT_CLASSIFIED_COLOR
        else:
            rows = bout_table[bout_table["group"] == group]
            a, b = rows["start_s"].to_numpy(), rows["end_s"].to_numpy()
            hover = [f"<b>{group}</b> · {LABELS[group]}<br>{_clock(x, start)}–{_clock(y, start)} ({y - x:.1f} s)"
                     f"<br>Mean certainty {c:.2f}" for x, y, c in zip(a, b, rows["mean_certainty"])]
            color = COLORS[group]
        if not len(a):
            fig.add_trace(go.Bar(x=[None], y=[lane], orientation="h", marker_color=color,
                                 name=group if group == NOT_CLASSIFIED else f"{group} · {LABELS[group]}",
                                 legendgroup=group), row=1, col=1)
            continue
        base = _axis_time(a, start)
        width_ms = (b - a) * 1000.0
        fig.add_trace(go.Bar(
            base=base, x=width_ms, y=[lane] * len(a), orientation="h", marker=dict(color=color, line_width=0),
            name=group if group == NOT_CLASSIFIED else f"{group} · {LABELS[group]}", legendgroup=group,
            hovertext=hover, hoverinfo="text", width=0.9,
        ), row=1, col=1)

    # Row 1, with reference labels: the reference groups in a lane above the predicted ones.
    if truth is not None:
        t_ref = predictions["time_s"].to_numpy(dtype=float)
        reference = np.array([g if g in GROUPS else NO_REFERENCE for g in truth], dtype=object)
        for key in GROUPS + [NO_REFERENCE]:
            runs = [r for r in _runs(t_ref, reference) if r[2] == key]
            if not runs:
                continue
            a = np.array([r[0] for r in runs]); b = np.array([r[1] for r in runs])
            name = "No reference label" if key == NO_REFERENCE else f"{key} · {LABELS[key]}"
            hover = [f"<b>Reference: {key if key in GROUPS else 'no label'}</b><br>{_clock(x, start)}–"
                     f"{_clock(y, start)} ({y - x:.1f} s)" for x, y in zip(a, b)]
            fig.add_trace(go.Bar(
                base=_axis_time(a, start), x=(b - a) * 1000.0, y=["Reference"] * len(a), orientation="h",
                marker=dict(color=COLORS.get(key, NOT_CLASSIFIED_COLOR), line_width=0), name=name,
                legendgroup=key, showlegend=key == NO_REFERENCE, hovertext=hover, hoverinfo="text", width=0.9,
            ), row=1, col=1)

    # Row 2: the signal, with each bout shaded in its group color (a light wash).
    xyz = recording.xyz.copy()
    xyz[~recording.valid] = np.nan
    if signal == "xyz":
        series = [("X", xyz[:, 0], "#3d3d3d"), ("Y", xyz[:, 1], "#7a7a7a"), ("Z", xyz[:, 2], "#b0b0b0")]
    else:
        series = [("Vector magnitude", np.linalg.norm(xyz, axis=1), "#2b2b2b")]
    lows, highs = [], []
    for name, values, color in series:
        tt, vv = _envelope(values, recording.sampling_rate)
        lows.append(np.nanmin(vv)); highs.append(np.nanmax(vv))
        fig.add_trace(go.Scattergl(x=_axis_time(tt, start), y=vv, mode="lines", line=dict(color=color, width=1),
                                   name=name, hoverinfo="skip", showlegend=signal == "xyz"), row=2, col=1)
    low, high = float(np.nanmin(lows)), float(np.nanmax(highs))
    pad = 0.05 * (high - low or 1)
    for group in GROUPS:
        rows = bout_table[bout_table["group"] == group]
        if rows.empty:
            continue
        centre = _axis_time((rows["start_s"] + rows["end_s"]).to_numpy() / 2, start)
        fig.add_trace(go.Bar(x=centre, y=[high - low + 2 * pad] * len(rows), base=low - pad,
                             width=(rows["duration_s"].to_numpy() * 1000.0), marker=dict(color=COLORS[group], line_width=0),
                             opacity=0.16, hoverinfo="skip", showlegend=False, legendgroup=group), row=2, col=1)

    # Row 3: certainty = highest group probability, with all four probabilities on hover.
    t = predictions["time_s"].to_numpy()
    certainty = predictions["certainty"].to_numpy()
    breaks = np.flatnonzero(np.abs(np.diff(t) - STEP) > 1e-6) + 1
    t_plot = np.insert(t, breaks, np.nan) if len(breaks) else t
    c_plot = np.insert(certainty, breaks, np.nan) if len(breaks) else certainty
    probs = predictions[[f"prob_{g}" for g in GROUPS]].to_numpy()
    hover = [f"<b>{g}</b> at {_clock(x, start)}<br>" + "<br>".join(f"{name}: {p:.2f}" for name, p in zip(GROUPS, row))
             for x, g, row in zip(t, predictions["group"], probs)]
    if len(breaks):
        hover = list(np.insert(np.array(hover, dtype=object), breaks, ""))
    fig.add_trace(go.Scattergl(x=_axis_time(t_plot, start), y=c_plot, mode="lines",
                               line=dict(color="#2b2b2b", width=1.5), fill="tozeroy", fillcolor="rgba(43,43,43,0.08)",
                               name="Certainty", hovertext=hover, hoverinfo="text", showlegend=False), row=3, col=1)
    fig.add_hline(y=UNCERTAIN, line=dict(color=INK_2, width=1.5, dash="dash"), row=3, col=1)

    fig.update_layout(barmode="overlay", height=height, bargap=0, hovermode="closest")
    if truth is None:
        fig.update_yaxes(showticklabels=False, showgrid=False, title_text="Group", row=1, col=1)
    else:
        fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=["Predicted", "Reference"],
                         row=1, col=1)
    fig.update_yaxes(range=[low - pad, high + pad], title_text="Acceleration (g)", row=2, col=1)
    fig.update_yaxes(range=[0, 1.02], tickvals=[0, UNCERTAIN, 1], ticktext=["0", f"{UNCERTAIN:g}", "1"],
                     title_text="Certainty", row=3, col=1)
    axis_title = "Clock time" if start is not None else "Time from the start of the recording (h:mm:ss)"
    fig.update_xaxes(type="date", tickformat="%H:%M:%S", showspikes=True, spikemode="across", spikesnap="cursor",
                     spikecolor=INK_2, spikethickness=1, spikedash="solid")
    fig.update_xaxes(title_text=axis_title, row=3, col=1)
    fig.update_xaxes(range=[_axis_time([0.0], start)[0], _axis_time([total], start)[0]])
    _style(fig)
    fig.update_layout(legend=dict(y=1.0, yanchor="bottom"), margin=dict(t=30))
    return fig


def composition_bar(table: pd.DataFrame) -> go.Figure:
    """Share of classified time in each group, as one 100% bar with labels inside the segments."""
    fig = go.Figure()
    rows = table[table["group"].isin(GROUPS)]
    for r in rows.itertuples():
        share = r.percent_of_classified_time
        fig.add_trace(go.Bar(
            x=[share], y=[""], orientation="h", name=f"{r.group} · {LABELS[r.group]}",
            marker=dict(color=COLORS[r.group], line=dict(color="#ffffff", width=2)),
            text=[f"{r.group} {share:.0f}%" if share >= 9 else ""], textposition="inside", insidetextanchor="middle",
            textfont=dict(color=TEXT_ON[r.group], size=13),
            hovertemplate=f"<b>{share:.1f}%</b> · {r.minutes:.1f} min<br>{r.group} · {LABELS[r.group]}<extra></extra>",
        ))
    fig.update_layout(barmode="stack", height=120, showlegend=False, bargap=0.2)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(showgrid=False, visible=False)
    _style(fig)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=30))
    return fig


def minute_chart(table: pd.DataFrame, start: pd.Timestamp | None) -> go.Figure:
    """Seconds in each group for every minute (stacked columns, 60 s per minute)."""
    fig = go.Figure()
    labels = [f"{m}" for m in table["minute"]]
    hover_time = [_clock(s, start) for s in table["start_s"]]
    for group in GROUPS + [NOT_CLASSIFIED]:
        color = COLORS.get(group, NOT_CLASSIFIED_COLOR)
        name = group if group == NOT_CLASSIFIED else f"{group} · {LABELS[group]}"
        fig.add_trace(go.Bar(
            x=labels, y=table[group], name=name, marker=dict(color=color, line=dict(color="#ffffff", width=1)),
            customdata=hover_time,
            hovertemplate=f"<b>%{{y:.1f}} s</b> {group}<br>Minute %{{x}} (from %{{customdata}})<extra></extra>",
        ))
    fig.update_layout(barmode="stack", height=360, bargap=0.25)
    fig.update_yaxes(range=[0, 60], tickvals=[0, 15, 30, 45, 60], title_text="Seconds")
    fig.update_xaxes(title_text="Minute of the recording", type="category", showgrid=False)
    _style(fig)
    fig.update_layout(legend=dict(traceorder="normal", y=1.04, yanchor="bottom"), margin=dict(t=70))
    return fig


# ----------------------------------------------------------------------------- comparison with reference labels
DISAGREE = "Disagreement"
DISAGREE_COLOR = "#191919"
NO_REFERENCE = "No reference label"
REFERENCE_SERIES = "#9c9c9c"  # neutral series colors, so that they do not compete with the group colors
PREDICTED_SERIES = "#2b2b2b"
HEAT = [[0.0, "#f4f8fd"], [0.2, "#cce3fd"], [0.4, "#84b9f3"], [0.6, "#338ced"], [0.8, "#1b64be"], [1.0, "#0e3d7e"]]


def _runs(times: np.ndarray, labels: np.ndarray) -> list[tuple[float, float, object]]:
    """Merge consecutive 0.5-s predictions with the same label into (start, end, label) intervals."""
    out: list[tuple[float, float, object]] = []
    if not len(times):
        return out
    start, current = 0, labels[0]
    for i in range(1, len(times) + 1):
        if i == len(times) or labels[i] != current or abs(times[i] - times[i - 1] - STEP) > 1e-6:
            out.append((times[start] - STEP / 2, times[i - 1] + STEP / 2, current))
            if i < len(times):
                start, current = i, labels[i]
    return out


def comparison_timeline(recording: Recording, predictions: pd.DataFrame, truth: np.ndarray,
                        height: int = 300) -> go.Figure:
    """Reference and predicted groups on one time axis, with the timestamps where they disagree."""
    start = recording.start_time
    t = predictions["time_s"].to_numpy(dtype=float)
    predicted = predictions["group"].to_numpy()
    reference = np.array([g if g in GROUPS else NO_REFERENCE for g in truth], dtype=object)
    compared = reference != NO_REFERENCE
    disagree = np.where(compared & (reference != predicted), DISAGREE, "")
    rows = {"Reference": _runs(t, reference), "Predicted": _runs(t, predicted),
            DISAGREE: [r for r in _runs(t, disagree) if r[2] == DISAGREE]}
    order = ["Reference", "Predicted", DISAGREE]
    fig = go.Figure()
    shown = set()
    for row in order:
        for key in GROUPS + [NO_REFERENCE, DISAGREE]:
            runs = [r for r in rows[row] if r[2] == key]
            if not runs:
                continue
            a = np.array([r[0] for r in runs]); b = np.array([r[1] for r in runs])
            if key in GROUPS:
                color, name = COLORS[key], f"{key} · {LABELS[key]}"
            elif key == NO_REFERENCE:
                color, name = NOT_CLASSIFIED_COLOR, "No reference label (not compared)"
            else:
                color, name = DISAGREE_COLOR, "Reference and prediction disagree"
            what = {"Reference": "Reference", "Predicted": "Predicted", DISAGREE: "Disagree"}[row]
            hover = [f"<b>{what}: {key if key in GROUPS else name}</b><br>{_clock(x, start)}–{_clock(y, start)} "
                     f"({y - x:.1f} s)" for x, y in zip(a, b)]
            fig.add_trace(go.Bar(
                base=_axis_time(a, start), x=(b - a) * 1000.0, y=[row] * len(a), orientation="h",
                marker=dict(color=color, line_width=0), name=name, legendgroup=key, showlegend=key not in shown,
                hovertext=hover, hoverinfo="text", width=0.8 if row != DISAGREE else 0.5))
            shown.add(key)
    fig.update_layout(barmode="overlay", height=height, bargap=0, hovermode="closest")
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], showgrid=False)
    axis_title = "Clock time" if start is not None else "Time from the start of the recording (h:mm:ss)"
    fig.update_xaxes(type="date", tickformat="%H:%M:%S", title_text=axis_title,
                     range=[_axis_time([0.0], start)[0], _axis_time([recording.duration_seconds], start)[0]])
    _style(fig)
    fig.update_layout(legend=dict(y=1.02, yanchor="bottom"), margin=dict(l=90, t=40))
    return fig


def confusion_heatmap(confusion: np.ndarray) -> go.Figure:
    """Rows: reference group; columns: predicted group; cells: share of the reference group's time."""
    counts = np.asarray(confusion, dtype=float)
    totals = counts.sum(1, keepdims=True)
    share = np.divide(100 * counts, totals, out=np.zeros_like(counts), where=totals > 0)
    minutes = counts * STEP / 60
    text = [[f"{share[i, j]:.0f}%" if totals[i, 0] else "–" for j in range(4)] for i in range(4)]
    hover = [[(f"Reference <b>{GROUPS[i]}</b>, predicted <b>{GROUPS[j]}</b><br>{share[i, j]:.1f}% of the "
               f"reference {GROUPS[i]} time ({minutes[i, j]:.1f} min)") if totals[i, 0] else
              f"No reference {GROUPS[i]} time" for j in range(4)] for i in range(4)]
    fig = go.Figure(go.Heatmap(
        z=share, x=GROUPS, y=GROUPS, hovertext=hover, hoverinfo="text",
        colorscale=HEAT, zmin=0, zmax=100, xgap=2, ygap=2, showscale=False))
    for i in range(4):  # cell labels: dark text on light cells, white on dark cells
        for j in range(4):
            fig.add_annotation(x=GROUPS[j], y=GROUPS[i], text=text[i][j], showarrow=False,
                               font=dict(color="#ffffff" if share[i, j] > 62 else INK, size=13))
    fig.update_yaxes(autorange="reversed", title_text="Reference", showgrid=False)
    fig.update_xaxes(title_text="Predicted", side="top", showgrid=False)
    _style(fig)
    fig.update_layout(height=330, margin=dict(l=80, r=10, t=60, b=10))
    return fig


def minutes_comparison(per_group: pd.DataFrame) -> go.Figure:
    """Minutes in each group according to the reference and to the prediction (compared timestamps only)."""
    fig = go.Figure()
    for column, name, color in [("reference_min", "Reference", REFERENCE_SERIES),
                                ("predicted_min", "Predicted", PREDICTED_SERIES)]:
        values = per_group[column].to_numpy(dtype=float)
        fig.add_trace(go.Bar(
            x=per_group["group"], y=values, name=name, marker=dict(color=color, line=dict(color="#ffffff", width=2)),
            text=[f"{v:.1f}" for v in values], textposition="outside", textfont=dict(color=INK, size=12),
            hovertemplate=f"<b>%{{y:.2f}} min</b> {name.lower()}<br>%{{x}}<extra></extra>"))
    top = float(np.nanmax(per_group[["reference_min", "predicted_min"]].to_numpy())) if len(per_group) else 1.0
    fig.update_layout(barmode="group", height=330, bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title_text="Minutes", range=[0, top * 1.18 or 1])
    fig.update_xaxes(showgrid=False)
    _style(fig)
    fig.update_layout(margin=dict(t=40))
    return fig
