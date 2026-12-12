"""Read raw triaxial accelerometer recordings.

Supported inputs
----------------
* ActiGraph ``.gt3x`` files (needs the ``pygt3x`` package);
* ActiLife RAW ``.csv`` exports (the 10-line file header gives the sampling rate and start time);
* other ``.csv``/``.txt`` files with X, Y and Z columns, with or without a time column;
* Excel files (``.xlsx``, ``.xls``) laid out like either of the above;
* NumPy ``.npy`` arrays of shape (N, 3).

Text and Excel tables may also hold a column of reference activity labels (one per sample),
which is read with the samples and compared with the predictions (see ``groundtruth.py``).

Reading is done in two steps. :func:`inspect_file` looks at a file without loading all of it
and reports what it found (format, sampling rate, start time, columns). :func:`read_recording`
then loads the samples, using any settings the user corrected.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

GRAVITY = 9.80665
ACTIGRAPH_RATES = (30, 40, 50, 60, 70, 80, 90, 100)
SUPPORTED_SUFFIXES = (".gt3x", ".csv", ".txt", ".xlsx", ".xls", ".npy")


@dataclass
class FileInfo:
    """What :func:`inspect_file` found in a file."""

    name: str
    format: str  # gt3x, actilife_csv, csv, excel, npy
    sampling_rate: float | None = None
    start_time: pd.Timestamp | None = None
    columns: list[str] = field(default_factory=list)
    xyz_columns: tuple[str, str, str] | None = None
    time_column: str | None = None
    label_column: str | None = None  # reference activity labels, if the table has them
    header_row: int | None = None  # row of the column names (None: no names)
    data_row: int = 0  # first row of samples
    delimiter: str = ","
    device: dict = field(default_factory=dict)
    preview: pd.DataFrame | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def needs_sampling_rate(self) -> bool:
        return self.sampling_rate is None and self.time_column is None

    @property
    def needs_columns(self) -> bool:
        return self.format not in ("gt3x", "npy") and self.xyz_columns is None


@dataclass
class ReadOptions:
    """Settings the user can set or correct before reading."""

    sampling_rate: float | None = None
    xyz_columns: tuple[str, str, str] | None = None
    time_column: str | None = None
    units: str = "auto"  # auto, g, mg, m/s2
    start_time: pd.Timestamp | None = None
    label_column: str | None = None  # None: the detected column; "" or "(none)": do not read labels


@dataclass
class Recording:
    """A loaded recording: acceleration in g on a regular sample grid."""

    name: str
    xyz: np.ndarray
    sampling_rate: float
    start_time: pd.Timestamp | None
    source_format: str
    valid: np.ndarray
    units: str = "g"
    device: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    idle: np.ndarray | None = None  # gt3x idle-sleep samples (a subset of ~valid)
    labels: np.ndarray | None = None  # reference label of each sample (text; None = no label)
    label_column: str | None = None
    # How the file gave its times, so that a separate reference-label file can be lined up with it:
    # "clock" (date/time text), "unix" (numeric Unix time), "elapsed" (numbers from some origin) or None.
    time_kind: str | None = None
    time_origin: float = 0.0  # elapsed time of the first sample, in seconds (time_kind "elapsed")
    time_scale: float = 1.0  # seconds per unit of the numeric time column

    @property
    def duration_seconds(self) -> float:
        return len(self.xyz) / self.sampling_rate


class FileReadError(ValueError):
    """The file could not be read; the message is written for the user."""


# ----------------------------------------------------------------------------- helpers
def _norm(name: object) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower())


_AXIS_EXACT = {
    axis: {axis, f"a{axis}", f"acc{axis}", f"accel{axis}", f"accelerometer{axis}", f"acceleration{axis}",
           f"{axis}axis", f"axis{axis}", f"{axis}g", f"acc{axis}g", f"{axis}acc", f"{axis}accel"}
    for axis in "xyz"
}
_TIME_NAMES = {"timestamp", "time", "datetime", "date", "t", "times", "timeseconds", "times", "seconds", "elapsedtime"}


def guess_xyz_columns(columns: list[str]) -> tuple[str, str, str] | None:
    found = []
    for axis in "xyz":
        match = [c for c in columns if _norm(c) in _AXIS_EXACT[axis]]
        if not match:
            match = [c for c in columns if _norm(c).endswith(axis) and "acc" in _norm(c)]
        if len(match) != 1:
            return None
        found.append(match[0])
    return tuple(found) if len(set(found)) == 3 else None  # type: ignore[return-value]


_COUNT_COLUMNS = {"axis1", "axis2", "axis3", "vectormagnitude", "vm", "steps", "counts", "activitycounts"}
COUNTS_ADVICE = ("The models need the raw acceleration (many samples per second, in g), not activity counts: "
                 "upload the .gt3x file, or export the recording from ActiLife as RAW data (.csv).")


def _counts_problem(info: FileInfo, epoch_seconds: float | None) -> str | None:
    """Why the file looks like epoch-level activity counts rather than raw acceleration, if it does."""
    if epoch_seconds:
        return f"its header gives an epoch period of {epoch_seconds:g} s"
    names = {re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in info.columns}
    found = sorted(names & _COUNT_COLUMNS)
    if found and info.xyz_columns is None:
        return "it has activity-count columns (" + ", ".join(found) + ")"
    return None


def _check_not_counts(info: FileInfo, epoch_seconds: float | None) -> None:
    reason = _counts_problem(info, epoch_seconds)
    if reason:
        raise FileReadError(f"{info.name} looks like an activity-counts (epoch) file: {reason}. {COUNTS_ADVICE}")


def _epoch_seconds(lines: list[str]) -> float | None:
    for line in lines[1:10]:
        m = re.search(r"epoch period\s*\(hh:mm:ss\)\s*(\d+):(\d+):(\d+)", line, re.I)
        if m:
            hours, minutes, seconds = (int(v) for v in m.groups())
            return float(hours * 3600 + minutes * 60 + seconds)
    return None


_LABEL_NAMES = {"label", "labels", "activity", "activities", "behavior", "behaviour", "class", "annotation",
                "annotations", "groundtruth", "truth", "reference", "target", "group", "activitygroup",
                "category", "state", "posture", "yorig", "ybehavior", "finelabel", "activitylabel", "behaviorcode",
                "behaviourcode", "activitycode", "observation", "observed", "code", "gt"}


def guess_label_column(columns: list[str], taken: set, sample_rows: list[list[str]]) -> str | None:
    """A column of reference activity labels: by its name, or by text values that name activities."""
    from .activities import VOCABULARY, normalize  # local import: activities imports groups only

    free = [c for c in columns if c not in taken]
    for c in free:
        if re.sub(r"[^a-z]", "", str(c).lower()) in _LABEL_NAMES:
            return c
    for c in free:
        i = columns.index(c)
        values = [str(r[i]).strip() for r in sample_rows if i < len(r) and str(r[i]).strip()]
        if values and not any(_is_number(v) for v in values) and \
                sum(normalize(v) in VOCABULARY for v in values) >= max(1, len(values) // 2):
            return c
    return None


def guess_time_column(columns: list[str]) -> str | None:
    for c in columns:
        n = _norm(c)
        if n in _TIME_NAMES or "timestamp" in n:
            return c
    return None


def snap_rate(rate: float) -> float:
    """Round a measured sampling rate to the nearest whole number (ActiGraph rates exactly)."""
    for standard in ACTIGRAPH_RATES:
        if abs(rate - standard) <= 0.02 * standard:
            return float(standard)
    return float(round(rate))


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _sniff_delimiter(lines: list[str]) -> str:
    sample = "\n".join(lines[:40])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", ";", "\t")}
        return max(counts, key=counts.get)


def _find_table(rows: list[list[str]]) -> tuple[int | None, int]:
    """Return (header_row, first_data_row): the first block of rows with >= 3 numeric fields."""
    for i in range(len(rows)):
        block = rows[i:i + 3]
        if len(block) == 3 and all(sum(_is_number(v.strip()) for v in r) >= 3 for r in block):
            if i > 0 and len(rows[i - 1]) >= 3 and sum(_is_number(v.strip()) for v in rows[i - 1]) < len(rows[i - 1]):
                return i - 1, i
            return None, i
    raise FileReadError("Could not find rows of numbers with at least three columns (X, Y and Z).")


def _actilife_header(lines: list[str]) -> tuple[float | None, pd.Timestamp | None, dict]:
    first = lines[0]
    rate_match = re.search(r"at\s+(\d+(?:\.\d+)?)\s*Hz", first, re.I)
    rate = float(rate_match.group(1)) if rate_match else None
    device = {}
    for key, pattern in [("device", r"ActiGraph\s+([\w+-]+)"), ("software", r"(ActiLife\s+v[\w.]+)"),
                         ("firmware", r"Firmware\s+v([\w.]+)")]:
        m = re.search(pattern, first)
        if m:
            device[key] = m.group(1)
    fmt_match = re.search(r"date format\s+(\S+)", first, re.I)
    date_format = fmt_match.group(1) if fmt_match else "M/d/yyyy"
    start_time = start_date = None
    for line in lines[1:10]:
        if line.lower().startswith("serial number"):
            device["serial_number"] = line.split(":", 1)[-1].strip()
        elif line.lower().startswith("start time"):
            start_time = line[len("start time"):].strip()
        elif line.lower().startswith("start date"):
            start_date = line[len("start date"):].strip()
    start = None
    if start_time and start_date:
        python_format = (date_format.replace("yyyy", "%Y").replace("MM", "%m").replace("M", "%m")
                         .replace("dd", "%d").replace("d", "%d"))
        for candidate in (python_format, "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"):
            try:
                start = pd.Timestamp(datetime.strptime(f"{start_date} {start_time}", f"{candidate} %H:%M:%S"))
                break
            except ValueError:
                continue
    return rate, start, device


def _ticks_to_timestamp(ticks: int | float | None) -> pd.Timestamp | None:
    """Convert .NET ticks (100-ns units since 0001-01-01), as stored in gt3x files."""
    try:
        ticks = int(ticks)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if ticks <= 0:
        return None
    return pd.Timestamp(datetime(1, 1, 1) + timedelta(microseconds=ticks // 10))


# ----------------------------------------------------------------------------- inspect
def inspect_file(path: str | Path, name: str | None = None) -> FileInfo:
    path = Path(path)
    name = name or path.name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise FileReadError(f"{name}: unsupported file type. Use .gt3x, .csv, .txt, .xlsx, .xls or .npy.")
    if suffix == ".gt3x":
        return _inspect_gt3x(path, name)
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r")
        info = FileInfo(name=name, format="npy")
        if array.ndim != 2 or array.shape[1] != 3:
            raise FileReadError(f"{name}: a .npy file must hold an array of shape (N, 3); found {array.shape}.")
        info.preview = pd.DataFrame(np.asarray(array[:5]), columns=["X", "Y", "Z"])
        return info
    if suffix in (".xlsx", ".xls"):
        return _inspect_excel(path, name)
    return _inspect_text(path, name)


def _inspect_gt3x(path: Path, name: str) -> FileInfo:
    reader_class = _gt3x_reader()
    info = FileInfo(name=name, format="gt3x")
    with reader_class(str(path)) as reader:
        meta = reader.info
        info.sampling_rate = float(meta.sample_rate) if getattr(meta, "sample_rate", None) else None
        info.start_time = _ticks_to_timestamp(getattr(meta, "start_date", None))
        info.device = {k: str(getattr(meta, k)) for k in ("device_type", "serial_number", "firmware")
                       if getattr(meta, k, None) not in (None, "")}
    return info


def _inspect_text(path: Path, name: str) -> FileInfo:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        lines = [handle.readline().rstrip("\r\n") for _ in range(80)]
    lines = [line for line in lines]
    while lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise FileReadError(f"{name}: the file is empty.")
    info = FileInfo(name=name, format="csv")
    offset = 0
    epoch = None
    if "actigraph" in lines[0].lower() or "actilife" in lines[0].lower():
        info.format = "actilife_csv"
        info.sampling_rate, info.start_time, info.device = _actilife_header(lines)
        epoch = _epoch_seconds(lines)
        offset = 10
    body = lines[offset:]
    info.delimiter = _sniff_delimiter(body)
    rows = list(csv.reader(body, delimiter=info.delimiter))
    header, first_data = _find_table(rows)
    info.header_row = None if header is None else header + offset
    info.data_row = first_data + offset
    width = max(len(r) for r in rows[first_data:first_data + 5])
    info.columns = ([c.strip() for c in rows[header]] if header is not None
                    else [f"column {i + 1}" for i in range(width)])
    _finish_table_info(info, rows[first_data:first_data + 5])
    _check_not_counts(info, epoch)
    return info


def _inspect_excel(path: Path, name: str) -> FileInfo:
    try:
        top = pd.read_excel(path, header=None, nrows=80, dtype=str)
    except ImportError as error:  # openpyxl / xlrd missing
        raise FileReadError(f"{name}: reading Excel files needs the openpyxl (.xlsx) or xlrd (.xls) package.") from error
    rows = [["" if pd.isna(v) else str(v) for v in r] for r in top.itertuples(index=False)]
    info = FileInfo(name=name, format="excel")
    first_cells = [r[0] for r in rows[:10] if r]
    epoch = None
    if first_cells and ("actigraph" in first_cells[0].lower() or "actilife" in first_cells[0].lower()):
        info.sampling_rate, info.start_time, info.device = _actilife_header(first_cells + [""] * 10)
        epoch = _epoch_seconds(first_cells)
    trimmed = [[v for v in r if v != ""] or [""] for r in rows]
    header, first_data = _find_table(trimmed)
    info.header_row, info.data_row = header, first_data
    width = len(rows[first_data])
    info.columns = ([str(v).strip() or f"column {i + 1}" for i, v in enumerate(rows[header])] if header is not None
                    else [f"column {i + 1}" for i in range(width)])
    _finish_table_info(info, rows[first_data:first_data + 5])
    _check_not_counts(info, epoch)
    return info


def _finish_table_info(info: FileInfo, sample_rows: list[list[str]]) -> None:
    info.xyz_columns = guess_xyz_columns(info.columns)
    if info.xyz_columns is None and info.header_row is None:
        numeric = [i for i, v in enumerate(sample_rows[0]) if _is_number(str(v).strip())]
        if len(numeric) == 3:
            info.xyz_columns = tuple(info.columns[i] for i in numeric)  # type: ignore[assignment]
    info.time_column = guess_time_column(info.columns)
    if info.xyz_columns and info.time_column in info.xyz_columns:
        info.time_column = None
    info.label_column = guess_label_column(info.columns, set(info.xyz_columns or ()) | {info.time_column},
                                           sample_rows)
    preview = pd.DataFrame([r[:len(info.columns)] + [""] * (len(info.columns) - len(r)) for r in sample_rows],
                           columns=info.columns)
    info.preview = preview
    if info.xyz_columns is None:
        info.problems.append("Choose which columns hold the X, Y and Z acceleration.")
    if info.sampling_rate is None and info.time_column is None:
        info.problems.append("Enter the sampling rate: the file has no header or time column that gives it.")


# ----------------------------------------------------------------------------- read
def read_recording(path: str | Path, info: FileInfo, options: ReadOptions | None = None) -> Recording:
    options = options or ReadOptions()
    path = Path(path)
    if info.format == "gt3x":
        recording = _read_gt3x(path, info)
    elif info.format == "npy":
        rate = options.sampling_rate or info.sampling_rate
        if not rate:
            raise FileReadError(f"{info.name}: enter the sampling rate.")
        xyz = np.asarray(np.load(path), dtype=np.float64)
        recording = Recording(info.name, xyz, float(rate), options.start_time, "npy", np.isfinite(xyz).all(1))
    else:
        recording = _read_table(path, info, options)
    if options.start_time is not None:
        recording.start_time = pd.Timestamp(options.start_time)
    _apply_units(recording, options.units)
    return recording


def scan_label_column(path: str | Path, info: FileInfo, column: str) -> pd.Series:
    """How often each value occurs in a table's label column (to check it before segmenting)."""
    from .activities import clean

    position = info.columns.index(column)
    if info.format == "excel":
        raw = pd.read_excel(path, header=None, skiprows=info.data_row, usecols=[position], dtype=str)
    else:
        raw = pd.read_csv(path, header=None, skiprows=info.data_row, usecols=[position], sep=info.delimiter,
                          encoding="utf-8-sig", low_memory=False, skip_blank_lines=True, dtype=str)
    values = pd.Series([clean(v) for v in raw.iloc[:, 0].tolist()], dtype=object)
    return values.fillna("").value_counts()


def _gt3x_reader():
    try:
        from pygt3x.reader import FileReader
    except ImportError as error:
        raise FileReadError(
            "Reading .gt3x files needs the pygt3x package (pip install pygt3x). "
            "Alternatively, export the recording from ActiLife as a RAW .csv file."
        ) from error
    return FileReader


def _read_gt3x(path: Path, info: FileInfo) -> Recording:
    reader_class = _gt3x_reader()
    with reader_class(str(path)) as reader:
        frame = reader.to_pandas()
        idle_used = bool(reader.idle_sleep_mode_activated)
    rate = float(info.sampling_rate)
    xyz = frame[["X", "Y", "Z"]].to_numpy(dtype=np.float64)
    seconds = frame.index.to_numpy(dtype=np.float64)
    idle = frame["IdleSleepMode"].to_numpy() > 0 if "IdleSleepMode" in frame else np.zeros(len(frame), bool)
    xyz, valid, idle, _ = _regular_grid(xyz, seconds - seconds[0], rate, idle)
    recording = Recording(info.name, xyz, rate, info.start_time, "gt3x", valid & ~idle, device=dict(info.device),
                          idle=idle)
    if idle_used and idle.any():
        recording.notes.append(f"Idle sleep mode: {idle.sum() / rate / 60:.1f} min without movement data were left out.")
    return recording


def _read_table(path: Path, info: FileInfo, options: ReadOptions) -> Recording:
    xyz_columns = options.xyz_columns or info.xyz_columns
    if not xyz_columns:
        raise FileReadError(f"{info.name}: choose the X, Y and Z columns.")
    time_column = options.time_column if options.time_column is not None else info.time_column
    if time_column in ("", "(none)"):
        time_column = None
    label_column = options.label_column if options.label_column is not None else info.label_column
    if label_column in ("", "(none)") or label_column in (time_column, *xyz_columns):
        label_column = None
    wanted = [c for c in [time_column, *xyz_columns, label_column] if c]
    positions = [info.columns.index(c) for c in wanted]
    text = {info.columns.index(label_column): str} if label_column else None
    if info.format == "excel":
        raw = pd.read_excel(path, header=None, skiprows=info.data_row, usecols=positions, dtype=text)
    else:
        raw = pd.read_csv(path, header=None, skiprows=info.data_row, usecols=positions, sep=info.delimiter,
                          encoding="utf-8-sig", low_memory=False, skip_blank_lines=True, dtype=text)
    raw.columns = [info.columns[p] for p in sorted(positions)]
    xyz = raw[list(xyz_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if len(xyz) == 0:
        raise FileReadError(f"{info.name}: no samples found.")
    labels = None
    if label_column:
        from .activities import clean
        labels = np.array([clean(v) for v in raw[label_column].tolist()], dtype=object)
    notes: list[str] = []
    rate = options.sampling_rate or info.sampling_rate
    start = info.start_time
    seconds = None
    time_kind, time_origin, time_scale = None, 0.0, 1.0
    if time_column:
        seconds, first, time_kind, time_scale = _parse_times(raw[time_column])
        if seconds is not None:
            time_origin = float(seconds[0]) if time_kind == "elapsed" else 0.0
            if start is None and first is not None:
                start = first
            all_steps = np.diff(seconds)
            all_steps = all_steps[np.isfinite(all_steps)]
            steps = all_steps[all_steps > 0]
            coarse = len(all_steps) > 0 and len(steps) < 0.5 * len(all_steps)
            if coarse:
                # Many rows share a time stamp (e.g. times rounded to whole seconds): count rows per second
                # instead, and do not place samples by their (rounded) times.
                values, counts = np.unique(seconds[np.isfinite(seconds)], return_counts=True)
                inner = counts[1:-1] if len(counts) > 2 else counts  # first and last stamps may be partial
                tick = float(np.median(np.diff(values))) if len(values) > 1 else 0.0
                measured = snap_rate(float(np.median(inner)) / tick) if tick > 0 else None
                if measured and rate and abs(measured - rate) > 0.02 * rate:
                    notes.append(f"The time column suggests about {measured:g} Hz, but {rate:g} Hz was used.")
                rate = rate or measured
                notes.append("The time column is too coarse to place each sample; samples were taken as evenly spaced.")
                seconds = None
            elif len(steps) and np.median(steps) >= 1.0:
                raise FileReadError(f"{info.name}: the time column has one row every {np.median(steps):g} s, so this "
                                    f"looks like epoch-level data (activity counts). {COUNTS_ADVICE}")
            if seconds is not None and len(steps):
                measured = snap_rate(1.0 / np.median(steps))
                if rate and abs(measured - rate) > 0.02 * rate:
                    notes.append(f"The time column suggests {measured:g} Hz, but {rate:g} Hz was used.")
                rate = rate or measured
    if not rate:
        raise FileReadError(f"{info.name}: enter the sampling rate (no header or time column gives it).")
    rate = float(rate)
    if seconds is not None and np.isfinite(seconds).all() and len(seconds) == len(xyz):
        xyz, valid, _, labels = _regular_grid(xyz, seconds - seconds[0], rate, None, labels)
    else:
        valid = np.isfinite(xyz).all(1)
    recording = Recording(info.name, xyz, rate, start, info.format, valid, device=dict(info.device), notes=notes,
                          labels=labels, label_column=label_column, time_kind=time_kind,
                          time_origin=time_origin, time_scale=time_scale)
    return recording


def _parse_times(values: pd.Series) -> tuple[np.ndarray | None, pd.Timestamp | None, str | None, float]:
    """(seconds, clock time of the first row, kind, seconds per unit) of a time column.

    kind is "unix" or "elapsed" for numbers, "clock" for date/time text, None if unreadable.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().mean() > 0.99:
        x = numeric.to_numpy(dtype=np.float64)
        step = np.nanmedian(np.diff(x)) if len(x) > 1 else 0
        scale = 1e-9 if step > 1e6 else 1e-3 if step >= 1 else 1.0  # nanoseconds, milliseconds, seconds
        x = x * scale
        if x[0] > 1e8:  # Unix time
            return x, pd.Timestamp(x[0], unit="s"), "unix", scale
        return x, None, "elapsed", scale
    times = parse_clock_times(values)
    if times is None:
        return None, None, None, 1.0
    seconds = (times - times.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    return seconds, pd.Timestamp(times.iloc[0]), "clock", 1.0


def _parse_time_column(values: pd.Series) -> tuple[np.ndarray | None, pd.Timestamp | None]:
    seconds, first, _, _ = _parse_times(values)
    return seconds, first


def parse_clock_times(values: pd.Series) -> pd.Series | None:
    """Date/time text as timestamps (time zone dropped), or None if under 99% parse."""
    try:
        times = pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        times = pd.to_datetime(values, errors="coerce")
    if times.notna().mean() < 0.99:
        return None
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_localize(None)
    return times


def _regular_grid(xyz: np.ndarray, seconds: np.ndarray, rate: float, flag: np.ndarray | None,
                  extra: np.ndarray | None = None):
    """Place samples on a regular grid; missing samples become invalid. extra (e.g. labels) follows the samples."""
    index = np.rint(seconds * rate).astype(np.int64)
    if len(index) and (np.all(np.diff(index) == 1) and index[0] == 0):
        valid = np.isfinite(xyz).all(1)
        return xyz, valid, (flag if flag is not None else np.zeros(len(xyz), bool)), extra
    if (np.diff(index) < 0).any():
        order = np.argsort(index, kind="stable")
        index, xyz = index[order], xyz[order]
        flag = flag[order] if flag is not None else None
        extra = extra[order] if extra is not None else None
    keep = np.r_[True, np.diff(index) > 0]  # drop duplicate timestamps
    index, xyz = index[keep], xyz[keep]
    flag = flag[keep] if flag is not None else None
    n = int(index[-1]) + 1
    grid = np.full((n, 3), np.nan)
    grid[index] = xyz
    flags = np.zeros(n, bool)
    if flag is not None:
        flags[index] = flag
    grid_extra = None
    if extra is not None:
        grid_extra = np.full(n, None, dtype=object)
        grid_extra[index] = extra[keep]
    valid = np.isfinite(grid).all(1)
    grid[~valid] = 0.0
    return grid, valid, flags, grid_extra


def _apply_units(recording: Recording, units: str) -> None:
    xyz, valid = recording.xyz, recording.valid
    if not valid.any():
        raise FileReadError(f"{recording.name}: the file contains no usable samples.")
    magnitude = float(np.median(np.linalg.norm(xyz[valid][:: max(1, valid.sum() // 50000)], axis=1)))
    if units == "auto":
        if 0.5 <= magnitude <= 2.0:
            units = "g"
        elif 5.0 <= magnitude <= 20.0:
            units = "m/s2"
        elif 500.0 <= magnitude <= 2000.0:
            units = "mg"
        else:
            units = "g"
            recording.notes.append(
                f"Could not tell the units (typical magnitude {magnitude:.3g}); the values were read as g."
            )
    factor = {"g": 1.0, "mg": 1e-3, "m/s2": 1.0 / GRAVITY}[units]
    if factor != 1.0:
        recording.xyz = xyz * factor
        recording.notes.append(f"Converted from {units} to g.")
    recording.units = units
    recording.xyz[~valid] = 0.0
