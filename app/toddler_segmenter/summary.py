"""Turn the 0.5-s predictions into bouts, totals and per-minute summaries.

Each prediction stands for 0.5 s of time, as in the paper: time in a group is the number of
predictions in that group times 0.5 s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .groups import GROUPS, NOT_CLASSIFIED

STEP = 0.5  # seconds per prediction
UNCERTAIN = 0.6  # predictions whose highest probability is below this are counted as uncertain


def add_clock_time(frame: pd.DataFrame, start: pd.Timestamp | None, columns: dict[str, str]) -> pd.DataFrame:
    """Add clock-time columns (e.g. time_s -> timestamp) when the start time is known."""
    if start is None:
        return frame
    frame = frame.copy()
    for source, target in columns.items():
        position = frame.columns.get_loc(source)
        frame.insert(position, target, (start + pd.to_timedelta(frame[source], unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-4])
    return frame


def bouts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Runs of consecutive predictions with the same group (a gap in the data ends a run)."""
    if predictions.empty:
        return pd.DataFrame(columns=["group", "start_s", "end_s", "duration_s", "mean_certainty"])
    t = predictions["time_s"].to_numpy()
    g = predictions["group"].to_numpy()
    breaks = np.r_[True, (g[1:] != g[:-1]) | (np.abs(np.diff(t) - STEP) > 1e-6)]
    run = np.cumsum(breaks) - 1
    frame = pd.DataFrame({"run": run, "group": g, "time_s": t, "certainty": predictions["certainty"].to_numpy()})
    result = frame.groupby("run").agg(group=("group", "first"), first=("time_s", "first"), last=("time_s", "last"),
                                      n=("time_s", "size"), mean_certainty=("certainty", "mean"))
    out = pd.DataFrame({
        "group": result["group"].to_numpy(),
        "start_s": result["first"].to_numpy() - STEP / 2,
        "end_s": result["last"].to_numpy() + STEP / 2,
        "duration_s": result["n"].to_numpy() * STEP,
        "mean_certainty": result["mean_certainty"].to_numpy(),
    })
    out.insert(0, "bout", np.arange(1, len(out) + 1))
    return out


def totals(predictions: pd.DataFrame, bout_table: pd.DataFrame, recording_seconds: float) -> pd.DataFrame:
    """Minutes, share of classified time and bout statistics for each group."""
    classified = len(predictions) * STEP
    rows = []
    for group in GROUPS:
        n = int((predictions["group"] == group).sum())
        b = bout_table[bout_table["group"] == group]
        rows.append({
            "group": group,
            "minutes": n * STEP / 60,
            "percent_of_classified_time": 100 * n * STEP / classified if classified else np.nan,
            "bouts": int(len(b)),
            "median_bout_s": float(b["duration_s"].median()) if len(b) else np.nan,
            "longest_bout_s": float(b["duration_s"].max()) if len(b) else np.nan,
            "mean_certainty": float(predictions.loc[predictions["group"] == group, "certainty"].mean()) if n else np.nan,
        })
    rows.append({"group": NOT_CLASSIFIED, "minutes": max(0.0, recording_seconds - classified) / 60,
                 "percent_of_classified_time": np.nan, "bouts": np.nan, "median_bout_s": np.nan,
                 "longest_bout_s": np.nan, "mean_certainty": np.nan})
    return pd.DataFrame(rows)


def per_minute(predictions: pd.DataFrame, recording_seconds: float) -> pd.DataFrame:
    """Seconds in each group for every minute of the recording."""
    minutes = int(np.ceil(recording_seconds / 60))
    index = np.floor(predictions["time_s"].to_numpy() / 60).astype(int)
    table = pd.DataFrame(0.0, index=pd.RangeIndex(minutes, name="minute"), columns=GROUPS)
    for group in GROUPS:
        counts = np.bincount(index[predictions["group"].to_numpy() == group], minlength=minutes)[:minutes]
        table[group] = counts * STEP
    length = np.minimum(60.0, recording_seconds - table.index.to_numpy() * 60.0)
    table[NOT_CLASSIFIED] = np.maximum(0.0, length - table[GROUPS].sum(1))
    table = table.reset_index()
    table["minute"] += 1
    table.insert(1, "start_s", (table["minute"] - 1) * 60.0)
    return table


def overview(predictions: pd.DataFrame, recording_seconds: float) -> dict:
    classified = len(predictions) * STEP
    uncertain = float((predictions["certainty"] < UNCERTAIN).mean() * 100) if len(predictions) else np.nan
    return {
        "recording_minutes": recording_seconds / 60,
        "classified_minutes": classified / 60,
        "not_classified_minutes": max(0.0, recording_seconds - classified) / 60,
        "uncertain_percent": uncertain,
        "mean_certainty": float(predictions["certainty"].mean()) if len(predictions) else np.nan,
    }
