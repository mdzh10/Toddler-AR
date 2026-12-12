"""Compare the predictions with reference (ground-truth) activity labels.

Reference labels can come from

* a label column of the recording file itself (one label per sample), or
* a separate file (.csv, .txt, .xlsx, .xls) with either
  - a time column and a label column (the label holds from its time until the next row; when the rows
    are evenly spaced, a gap of more than 1.5 row spacings has no label),
  - start and end columns and a label column (labelled bouts), or
  - a label column only, with one row per sample of the recording.

Times in a separate file must use the same format as the recording: clock times (with or
without a date), Unix time, or elapsed time in the units of the recording's time column
(seconds from the start of the recording when the recording has no time column).

Each 0.5-s prediction is compared with the reference label at its centre time, as in the paper.
The labels are assigned to the four groups with :mod:`activities`; timestamps without a label,
with "falling" (left out in the study) or with labels the user did not assign are not compared.
The metrics are those of the paper (``scripts/140_retained_temporal_evaluation.py``).
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import activities
from .groups import GROUPS
from .readers import FileReadError, Recording, _is_number, _sniff_delimiter, parse_clock_times

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from toddler_ar.sequence_evaluation import (  # noqa: E402
    Segment, normalized_edit_score, run_length_segments, temporal_iou)

STEP = 0.5  # seconds between predictions
REFERENCE_SUFFIXES = (".csv", ".txt", ".xlsx", ".xls")

_START_NAMES = {"start", "starttime", "begin", "begintime", "onset", "from", "starts", "startsec", "starts",
                "timestart", "tstart", "startclock", "starttimestamp", "boutstart", "segmentstart"}
_END_NAMES = {"end", "endtime", "stop", "stoptime", "to", "finish", "ends", "endsec", "timeend", "tend",
              "endclock", "endtimestamp", "boutend", "segmentend"}
_TIME_NAMES = {"timestamp", "time", "datetime", "date", "t", "times", "timeseconds", "seconds", "elapsedtime",
               "sec", "secs", "elapsed", "timestampms", "ms", "milliseconds"}
_LABEL_NAMES = {"label", "labels", "activity", "activities", "behavior", "behaviour", "class", "annotation",
                "annotations", "groundtruth", "truth", "reference", "target", "group", "activitygroup",
                "category", "state", "posture", "yorig", "ybehavior", "finelabel", "activitylabel", "behaviorcode",
                "behaviourcode", "activitycode", "observation", "observed", "code", "gt"}


def _key(name: object) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower())


# ----------------------------------------------------------------------------- separate reference files
@dataclass
class ReferenceFile:
    """What :func:`inspect_reference` found in a separate reference-label file."""

    name: str
    columns: list[str]
    rows: list[list[str]]  # every row of the table (as text), after any file header
    label_column: str | None = None
    time_column: str | None = None
    start_column: str | None = None
    end_column: str | None = None
    preview: pd.DataFrame | None = None

    @property
    def layout(self) -> str:
        if self.start_column and self.end_column:
            return "bouts"
        return "timestamps" if self.time_column else "rows"

    def values(self, column: str) -> list[str | None]:
        i = self.columns.index(column)
        return [activities.clean(r[i]) if i < len(r) else None for r in self.rows]

    def label_counts(self) -> pd.Series:
        if not self.label_column:
            return pd.Series(dtype=int)
        return pd.Series(self.values(self.label_column), dtype=object).fillna("").value_counts()


def _table_rows(path: Path, name: str) -> list[list[str]]:
    suffix = Path(name).suffix.lower()
    if suffix not in REFERENCE_SUFFIXES:
        raise FileReadError(f"{name}: use a .csv, .txt, .xlsx or .xls file for the reference labels.")
    if suffix in (".xlsx", ".xls"):
        try:
            frame = pd.read_excel(path, header=None, dtype=str)
        except ImportError as error:
            raise FileReadError(f"{name}: reading Excel files needs the openpyxl (.xlsx) or xlrd (.xls) package.") \
                from error
        rows = [["" if pd.isna(v) else str(v).strip() for v in r] for r in frame.itertuples(index=False)]
    else:
        with Path(path).open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            lines = handle.read().splitlines()
        if lines and ("actigraph" in lines[0].lower() or "actilife" in lines[0].lower()):
            lines = lines[10:]  # ActiLife file header
        lines = [line for line in lines if line.strip()]
        if not lines:
            raise FileReadError(f"{name}: the file is empty.")
        delimiter = _sniff_delimiter(lines[:40])
        rows = [[v.strip() for v in r] for r in csv.reader(lines, delimiter=delimiter)]
    rows = [r for r in rows if any(v for v in r)]
    if not rows:
        raise FileReadError(f"{name}: the file is empty.")
    return rows


def _is_header(row: list[str], next_row: list[str] | None) -> bool:
    keys = {_key(v) for v in row}
    if keys & (_START_NAMES | _END_NAMES | _TIME_NAMES | _LABEL_NAMES | {"x", "y", "z"}):
        return True
    if all(_is_number(v) for v in row if v):
        return False
    # A first row of text above rows with numbers in the same places is a header.
    return next_row is not None and any(not _is_number(a) and _is_number(b) for a, b in zip(row, next_row) if a)


def inspect_reference(path: str | Path, name: str | None = None) -> ReferenceFile:
    path = Path(path)
    name = name or path.name
    rows = _table_rows(path, name)
    header = _is_header(rows[0], rows[1] if len(rows) > 1 else None)
    width = max(len(r) for r in rows[:50])
    columns = ([v or f"column {i + 1}" for i, v in enumerate(rows[0])] + [f"column {i + 1}" for i in
                                                                         range(len(rows[0]), width)]
               if header else [f"column {i + 1}" for i in range(width)])
    body = rows[1:] if header else rows
    if not body:
        raise FileReadError(f"{name}: the file has no rows of labels.")
    ref = ReferenceFile(name=name, columns=columns, rows=body)
    keys = {c: _key(c) for c in columns}
    ref.start_column = next((c for c in columns if keys[c] in _START_NAMES), None)
    ref.end_column = next((c for c in columns if keys[c] in _END_NAMES), None)
    if not (ref.start_column and ref.end_column):
        ref.start_column = ref.end_column = None
        ref.time_column = next((c for c in columns if keys[c] in _TIME_NAMES or "timestamp" in keys[c]), None)
    taken = {ref.time_column, ref.start_column, ref.end_column}
    ref.label_column = guess_label_column(ref, taken)
    if ref.time_column is None and ref.start_column is None:
        # No named time column: a column of times next to the labels is still recognized.
        for c in columns:
            if c in taken or c == ref.label_column:
                continue
            sample = pd.Series(ref.values(c)[:200]).dropna()
            if len(sample) and parse_clock_times(sample) is not None and not all(_is_number(v) for v in sample):
                ref.time_column = c
                break
    preview = [r[:len(columns)] + [""] * (len(columns) - len(r)) for r in body[:5]]
    ref.preview = pd.DataFrame(preview, columns=columns)
    return ref


def guess_label_column(ref: ReferenceFile, taken: set) -> str | None:
    free = [c for c in ref.columns if c not in taken]
    for c in free:
        if _key(c) in _LABEL_NAMES:
            return c
    best, best_share = None, 0.0
    for c in free:
        values = [v for v in ref.values(c)[:2000] if v is not None]
        if not values:
            continue
        if all(_is_number(v) for v in values) and not activities.is_numeric(values):
            continue  # measurements, not codes
        share = activities.recognized_share(values)
        if share > best_share:
            best, best_share = c, share
    if best is not None and best_share >= 0.5:
        return best
    text = [c for c in free if not all(_is_number(v) for v in ref.values(c)[:200] if v is not None)]
    return text[0] if len(text) == 1 else None


# ----------------------------------------------------------------------------- lining up with the recording
@dataclass
class Reference:
    """Reference labels lined up with a recording's timeline (seconds from its first sample)."""

    source: str  # where the labels came from, for the user
    layout: str  # samples, timestamps, bouts
    times: np.ndarray  # samples/timestamps: time of each label; bouts: start of each bout
    values: np.ndarray  # raw labels (text or None)
    ends: np.ndarray | None = None  # bouts: end of each bout
    tolerance: float = 0.0  # timestamps: longest time a label holds after its row
    notes: list[str] = field(default_factory=list)

    def at(self, t: np.ndarray) -> np.ndarray:
        """The raw label in force at each time (None where there is none)."""
        t = np.asarray(t, dtype=float)
        out = np.full(len(t), None, dtype=object)
        if not len(self.times):
            return out
        if self.layout == "bouts":
            # The latest-starting bout that covers t.
            order = np.argsort(self.times, kind="stable")
            starts, ends, values = self.times[order], self.ends[order], self.values[order]
            i = np.searchsorted(starts, t + 1e-9, side="right") - 1
            ok = i >= 0
            ok[ok] &= t[ok] < ends[i[ok]] - 1e-9
            out[ok] = values[i[ok]]
            return out
        i = np.searchsorted(self.times, t + 1e-9, side="right") - 1
        ok = i >= 0
        ok[ok] &= (t[ok] - self.times[i[ok]]) <= self.tolerance + 1e-9
        out[ok] = self.values[i[ok]]
        return out


def from_recording(recording: Recording) -> Reference | None:
    """Labels read from a column of the recording file (one per sample)."""
    if recording.labels is None:
        return None
    times = np.arange(len(recording.labels)) / recording.sampling_rate
    return Reference(source=f"column '{recording.label_column}' of the recording", layout="samples",
                     times=times, values=recording.labels, tolerance=0.5 / recording.sampling_rate)


def _seconds_of_day(times: pd.Series) -> np.ndarray:
    return (times - times.dt.normalize()).dt.total_seconds().to_numpy(dtype=float)


def _has_date(values: list[str]) -> bool:
    sample = [v for v in values[:200] if v]
    return bool(sample) and all(re.search(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", v) for v in sample)


def _to_recording_seconds(values: list[str | None], recording: Recording, what: str) -> np.ndarray:
    """Times from a reference file as seconds from the recording's first sample (NaN if unreadable)."""
    series = pd.Series(values, dtype=object)
    present = series.dropna()
    if present.empty:
        raise FileReadError(f"The {what} column is empty.")
    numeric = pd.to_numeric(series, errors="coerce")
    start = recording.start_time
    if numeric.notna().sum() >= 0.99 * len(present):
        x = numeric.to_numpy(dtype=float)
        median = float(np.nanmedian(x))
        if median > 1e8:  # Unix time (s, ms or ns)
            scale = 1.0 if median < 1e11 else 1e-3 if median < 1e14 else 1e-9
            if start is None:
                raise FileReadError("The reference labels give Unix times, but the start time of the recording is "
                                    "unknown.")
            return x * scale - (start - pd.Timestamp(0)).total_seconds()
        if recording.time_kind == "elapsed":  # same units and origin as the recording's time column
            return x * recording.time_scale - recording.time_origin
        span, duration = float(np.nanmax(x) - np.nanmin(x)), recording.duration_seconds
        slack = max(5.0, 0.05 * duration)
        scale = 1.0 if span <= duration + slack or span / 1000 > duration + slack else 1e-3
        return x * scale
    times = parse_clock_times(present)
    if times is None:
        raise FileReadError(f"The {what} column holds neither numbers nor clock times "
                            f"(for example '{present.iloc[0]}').")
    if start is None:
        raise FileReadError("The reference labels give clock times, but the start time of the recording is unknown. "
                            "Give the labels as seconds from the start of the recording instead, or use a recording "
                            "file that states its start time.")
    out = np.full(len(series), np.nan)
    if _has_date(list(present)):
        out[present.index] = (times - start).dt.total_seconds().to_numpy(dtype=float)
    else:  # time of day only: line up with the recording's start time of day
        seconds = _seconds_of_day(times) - _seconds_of_day(pd.Series([start]))[0]
        seconds[seconds < -6 * 3600] += 24 * 3600  # recording that passes midnight
        out[present.index] = seconds
    return out


def from_file(ref: ReferenceFile, recording: Recording) -> Reference:
    """Line up a separate reference-label file with a recording."""
    if not ref.label_column:
        raise FileReadError(f"{ref.name}: choose the column that holds the labels.")
    labels = np.array(ref.values(ref.label_column), dtype=object)
    notes = []
    if ref.layout == "bouts":
        starts = _to_recording_seconds(ref.values(ref.start_column), recording, "start")
        ends = _to_recording_seconds(ref.values(ref.end_column), recording, "end")
        ok = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
        if (~ok).any():
            notes.append(f"{int((~ok).sum())} rows without a valid start and end were skipped.")
        reference = Reference(f"file {ref.name}", "bouts", starts[ok], labels[ok], ends=ends[ok], notes=notes)
        first, last = (float(starts[ok].min()), float(ends[ok].max())) if ok.any() else (np.nan, np.nan)
    elif ref.layout == "timestamps":
        times = _to_recording_seconds(ref.values(ref.time_column), recording, "time")
        ok = np.isfinite(times)
        times, labels = times[ok], labels[ok]
        order = np.argsort(times, kind="stable")
        times, labels = times[order], labels[order]
        steps = np.diff(times)
        steps = steps[steps > 0]
        step = float(np.median(steps)) if len(steps) else STEP
        regular = len(steps) > 0 and np.mean(np.abs(steps - step) <= 0.1 * step) >= 0.8
        if regular or not len(steps):
            # Evenly spaced rows (e.g. one per sample or per 0.5 s): a gap of more than 1.5 row spacings
            # has no label.
            reference = Reference(f"file {ref.name}", "timestamps", times, labels, tolerance=1.5 * step,
                                  notes=notes)
        else:
            # Unevenly spaced rows (e.g. one row per change of activity): each label holds until the next
            # row; the last one for a typical row spacing.
            ends = np.r_[times[1:], times[-1] + step]
            reference = Reference(f"file {ref.name}", "bouts", times, labels, ends=ends, notes=notes)
        first, last = (float(times[0]), float(times[-1]) + step) if len(times) else (np.nan, np.nan)
    else:
        n = len(recording.xyz)
        if len(labels) != n:
            raise FileReadError(f"{ref.name} has no time column and {len(labels):,} labels, but the recording has "
                                f"{n:,} samples. Add a time column (in the same format as the recording's times), "
                                "or give exactly one label per sample.")
        return Reference(f"file {ref.name}", "samples", np.arange(n) / recording.sampling_rate, labels,
                         tolerance=0.5 / recording.sampling_rate)
    duration = recording.duration_seconds
    if not np.isfinite(first) or last <= 0 or first >= duration:
        raise FileReadError(f"The reference labels ({_span(first, last)} from the start of the recording) do not "
                            f"overlap the recording (0:00:00–{_clock(duration)}). Check that both files use the "
                            "same clock or time origin.")
    return reference


def _clock(seconds: float) -> str:
    sign = "-" if seconds < 0 else ""
    total = int(round(abs(seconds)))
    return f"{sign}{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _span(first: float, last: float) -> str:
    if not np.isfinite(first):
        return "no readable times"
    return f"{_clock(first)}–{_clock(last)}"


# ----------------------------------------------------------------------------- mapping and metrics
def label_table(raw: np.ndarray, mapping: dict[str, str | None], scheme: str) -> pd.DataFrame:
    """Each distinct reference label at the prediction timestamps: meaning, group, minutes, status."""
    values = pd.Series(raw, dtype=object).fillna("")
    counts = values.value_counts()
    rows = []
    for value, count in counts.items():
        meaning, _, found = activities.interpret(value or None, scheme)
        group = mapping.get(value) if value else None
        if found == activities.STATUS_MISSING:
            status = activities.STATUS_MISSING
        elif group in GROUPS:
            status = activities.STATUS_COMPARED
        elif found == activities.STATUS_EXCLUDED:
            status = activities.STATUS_EXCLUDED
        elif found == activities.STATUS_UNKNOWN:
            status = "not recognized (not compared)"
        else:
            status = "not compared (your choice)"
        if found == activities.STATUS_EXCLUDED:
            meaning = f"{meaning} (left out in the study)"
        rows.append({"label": value if value else "(empty)", "recognized_as": meaning,
                     "group": group if group in GROUPS else activities.NOT_COMPARED,
                     "minutes": round(count * STEP / 60, 2), "status": status})
    return pd.DataFrame(rows, columns=["label", "recognized_as", "group", "minutes", "status"])


def truth_groups(raw: np.ndarray, mapping: dict[str, str | None]) -> np.ndarray:
    return np.array([mapping.get(v) if v is not None else None for v in raw], dtype=object)


@dataclass
class Comparison:
    compared: np.ndarray  # bool per prediction
    truth: np.ndarray  # group per prediction (None where not compared)
    confusion: np.ndarray  # 4 x 4 counts of 0.5-s timestamps, rows = reference, columns = predicted
    metrics: dict
    per_group: pd.DataFrame

    @property
    def available(self) -> bool:
        return bool(self.compared.any())


def _blocks(t: np.ndarray) -> list[tuple[int, int]]:
    split = np.flatnonzero(np.abs(np.diff(t) - STEP) > 1e-6) + 1
    return list(zip(np.r_[0, split].astype(int), np.r_[split, len(t)].astype(int)))


def segment_f1_counts(truth: list[Segment], prediction: list[Segment], threshold: float):
    """The paper's one-to-one segmental F1 (sequence_evaluation.segment_f1_counts), restricted to overlapping
    candidates so that long recordings stay fast; the result is identical (tested)."""
    by_label: dict[int, list[int]] = {}
    for index, segment in enumerate(truth):
        by_label.setdefault(segment.label, []).append(index)
    starts = {label: np.array([truth[i].start for i in idx]) for label, idx in by_label.items()}
    max_length = {label: max(truth[i].length for i in idx) for label, idx in by_label.items()}
    used: set[int] = set()
    tp = fp = 0
    for predicted in prediction:
        best_iou, best_index = 0.0, -1
        candidates = by_label.get(predicted.label, [])
        if candidates:
            lo = np.searchsorted(starts[predicted.label], predicted.start - max_length[predicted.label], side="left")
            hi = np.searchsorted(starts[predicted.label], predicted.stop, side="left")
            for index in candidates[lo:hi]:
                if index in used:
                    continue
                overlap = temporal_iou(predicted, truth[index])
                if overlap > best_iou:
                    best_iou, best_index = overlap, index
        if best_index >= 0 and best_iou >= threshold:
            tp += 1
            used.add(best_index)
        else:
            fp += 1
    fn = len(truth) - len(used)
    denominator = 2 * tp + fp + fn
    return tp, fp, fn, float(2 * tp / denominator) if denominator else 0.0


def compare(predictions: pd.DataFrame, raw: np.ndarray, mapping: dict[str, str | None]) -> Comparison:
    truth = truth_groups(raw, mapping)
    compared = np.array([g in GROUPS for g in truth], dtype=bool)
    index = {g: i for i, g in enumerate(GROUPS)}
    t = predictions["time_s"].to_numpy(dtype=float)[compared]
    y = np.array([index[g] for g in truth[compared]], dtype=np.int64)
    p = np.array([index[g] for g in predictions["group"].to_numpy()[compared]], dtype=np.int64)
    cm = np.bincount(4 * y + p, minlength=16).reshape(4, 4) if len(y) else np.zeros((4, 4), dtype=np.int64)
    support, predicted = cm.sum(1), cm.sum(0)
    diag = cm.diagonal().astype(float)
    f1 = np.divide(2 * diag, support + predicted, out=np.zeros(4), where=(support + predicted) > 0)
    precision = np.divide(diag, predicted, out=np.full(4, np.nan), where=predicted > 0)
    recall = np.divide(diag, support, out=np.full(4, np.nan), where=support > 0)
    n = int(len(y))
    metrics: dict = {"compared_timestamps": n, "compared_minutes": n * STEP / 60,
                     "prediction_timestamps": int(len(predictions)),
                     "compared_percent": 100.0 * n / len(predictions) if len(predictions) else 0.0}
    if n:
        observed = float(np.trace(cm) / n)
        expected = float((support * predicted).sum() / n ** 2)
        blocks = _blocks(t)
        actual = run_length_segments(y, blocks)
        guessed = run_length_segments(p, blocks)
        metrics.update(
            macro_f1=float(f1[support > 0].mean()),
            accuracy=observed,
            kappa=(observed - expected) / (1 - expected) if expected < 1 else float("nan"),
            minutes_mae=float(np.abs(support - predicted).mean() * STEP / 60),
            reference_bouts=len(actual), predicted_bouts=len(guessed),
        )
        for threshold in (0.1, 0.25, 0.5):
            metrics[f"segment_f1_{int(round(100 * threshold))}"] = segment_f1_counts(actual, guessed, threshold)[3]
        # Edit distance grows with the product of the bout counts; skip it for very long recordings.
        metrics["edit"] = (normalized_edit_score(actual, guessed)
                           if len(actual) * len(guessed) <= 25_000_000 else float("nan"))
    bouts_true = {g: 0 for g in GROUPS}
    bouts_pred = {g: 0 for g in GROUPS}
    if n:
        for s in actual:
            bouts_true[GROUPS[s.label]] += 1
        for s in guessed:
            bouts_pred[GROUPS[s.label]] += 1
    per_group = pd.DataFrame({
        "group": GROUPS,
        "reference_min": support * STEP / 60,
        "predicted_min": predicted * STEP / 60,
        "difference_min": (predicted - support) * STEP / 60,
        "precision": precision,
        "recall": recall,
        "f1": np.where((support + predicted) > 0, f1, np.nan),
        "reference_bouts": [bouts_true[g] for g in GROUPS],
        "predicted_bouts": [bouts_pred[g] for g in GROUPS],
    })
    return Comparison(compared, truth, cm, metrics, per_group)
