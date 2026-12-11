"""Bout extraction and descriptive temporal statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


QUANTILES = (0.10, 0.25, 1 / 3, 0.50, 2 / 3, 0.75, 0.90)


@dataclass(frozen=True)
class BoutArrays:
    label: np.ndarray
    start: np.ndarray
    end: np.ndarray

    @property
    def length(self) -> np.ndarray:
        return self.end - self.start


def extract_bouts(labels: np.ndarray, valid_mask: np.ndarray | None = None) -> BoutArrays:
    """Extract maximal contiguous valid runs of the same label.

    Invalid observations break bouts. A class on opposite sides of an invalid
    interval is therefore represented by two bouts, and no transition is
    inferred across that gap.
    """

    labels = np.asarray(labels).reshape(-1)
    if valid_mask is None:
        valid = labels >= 0
    else:
        valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if len(valid) != len(labels):
            raise ValueError("Label and valid-mask lengths differ")
    if len(labels) == 0:
        empty = np.array([], dtype=np.int64)
        return BoutArrays(label=empty, start=empty, end=empty)

    run_start = valid & np.r_[True, (~valid[:-1]) | (labels[1:] != labels[:-1])]
    starts = np.flatnonzero(run_start)
    if len(starts) == 0:
        empty = np.array([], dtype=np.int64)
        return BoutArrays(label=empty, start=empty, end=empty)

    run_end = valid & np.r_[(~valid[1:]) | (labels[:-1] != labels[1:]), True]
    ends = np.flatnonzero(run_end) + 1
    if len(starts) != len(ends):
        raise RuntimeError("Bout start/end extraction produced inconsistent counts")
    return BoutArrays(
        label=labels[starts].astype(np.int64, copy=False),
        start=starts.astype(np.int64, copy=False),
        end=ends.astype(np.int64, copy=False),
    )


def count_adjacent_transitions(labels: np.ndarray, valid_mask: np.ndarray) -> int:
    """Count label changes only when both adjacent samples are valid."""

    labels = np.asarray(labels).reshape(-1)
    valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
    if len(labels) != len(valid):
        raise ValueError("Label and valid-mask lengths differ")
    if len(labels) < 2:
        return 0
    return int(np.count_nonzero(valid[:-1] & valid[1:] & (labels[:-1] != labels[1:])))


def summarize_bout_durations(
    bouts: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Summarize duration distributions for the requested label grouping."""

    rows: list[dict] = []
    grouper = group_columns[0] if len(group_columns) == 1 else group_columns
    for keys, group in bouts.groupby(grouper, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        durations = group["duration_seconds"].to_numpy(dtype=float)
        quantiles = np.quantile(durations, QUANTILES)
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "n_bouts": len(group),
                "n_subjects": group["subject_id"].nunique(),
                "total_duration_seconds": float(durations.sum()),
                "mean_duration_seconds": float(np.mean(durations)),
                "std_duration_seconds": float(np.std(durations, ddof=1)) if len(durations) > 1 else 0.0,
                "min_duration_seconds": float(np.min(durations)),
                "p10_seconds": float(quantiles[0]),
                "p25_seconds": float(quantiles[1]),
                "p33_seconds": float(quantiles[2]),
                "median_seconds": float(quantiles[3]),
                "p67_seconds": float(quantiles[4]),
                "p75_seconds": float(quantiles[5]),
                "p90_seconds": float(quantiles[6]),
                "max_duration_seconds": float(np.max(durations)),
                "iqr_seconds": float(quantiles[5] - quantiles[1]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def context_support_table(
    bouts: pd.DataFrame,
    group_columns: list[str],
    contexts_seconds: list[int],
    overlap_fraction: float = 0.5,
) -> pd.DataFrame:
    """Describe how observed bout durations support each candidate context."""

    if not 0 <= overlap_fraction < 1:
        raise ValueError("Overlap fraction must be in [0, 1)")
    rows: list[dict] = []
    grouper = group_columns[0] if len(group_columns) == 1 else group_columns
    for keys, group in bouts.groupby(grouper, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        durations = group["duration_seconds"].to_numpy(dtype=float)
        total_duration = float(durations.sum())
        for context in contexts_seconds:
            qualifying = durations >= context
            hop = context * (1.0 - overlap_fraction)
            pure_windows = np.where(
                qualifying,
                1 + np.floor((durations - context) / hop),
                0,
            )
            row = dict(zip(group_columns, keys))
            row.update(
                {
                    "context_seconds": context,
                    "total_bouts": len(durations),
                    "bouts_at_least_context": int(np.count_nonzero(qualifying)),
                    "fraction_bouts_at_least_context": float(np.mean(qualifying)),
                    "fraction_duration_in_bouts_at_least_context": (
                        float(durations[qualifying].sum() / total_duration) if total_duration else np.nan
                    ),
                    "possible_pure_windows_50pct_overlap": int(pure_windows.sum()),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def shannon_entropy(labels: np.ndarray) -> float:
    """Natural-log class entropy of a one-dimensional valid label array."""

    labels = np.asarray(labels).reshape(-1)
    if len(labels) == 0:
        return np.nan
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))
