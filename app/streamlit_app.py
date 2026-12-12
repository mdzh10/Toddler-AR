"""Toddler activity segmenter - a local web interface.

Start it with ``python app/launch.py`` (or ``streamlit run app/streamlit_app.py``). Everything runs
on this computer: recordings are read from the browser into the local Python process and are not
sent anywhere else.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toddler_segmenter import engine, plots, readers, setup_local  # noqa: E402
from toddler_segmenter.groups import COLORS, DEFINITIONS, EXAMPLES, GROUPS, LABELS  # noqa: E402
from toddler_segmenter.report import Result, zip_results  # noqa: E402
from toddler_segmenter.summary import UNCERTAIN  # noqa: E402

WEIGHTS = Path(os.environ.get("TODDLER_AR_WEIGHTS", engine.DEFAULT_WEIGHTS))
UPSTREAM = Path(os.environ.get("TODDLER_AR_UPSTREAM", engine.DEFAULT_UPSTREAM))
QUICK_MODELS = 8

st.set_page_config(page_title="Toddler activity segmenter", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
.group-card {background:#fff; border-radius:8px; padding:12px 14px 10px; box-shadow:0 0 0 1px rgba(11,11,11,.10);
             height:100%;}
.group-card .code {font-weight:700; font-size:0.95rem; color:#191919;}
.group-card .label {color:#666; font-size:0.85rem;}
.group-card .value {font-size:1.6rem; font-weight:600; color:#191919; margin-top:4px; font-variant-numeric:tabular-nums;}
.group-card .sub {color:#666; font-size:0.82rem;}
.group-card .text {color:#333; font-size:0.86rem; margin-top:6px;}
.swatch {display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px;}
.meta {color:#666; font-size:0.92rem; margin:-0.4rem 0 0.8rem;}
.check {margin:0.35rem 0;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- cached work
@st.cache_resource(show_spinner="Loading the models…")
def get_bank(weights: str, upstream: str, device: str) -> engine.ModelBank:
    return engine.ModelBank(Path(weights), Path(upstream), device=device)


def file_key(upload) -> str:
    return hashlib.sha1(upload.getvalue()).hexdigest()[:16] + "_" + upload.name


def with_temp_file(upload, action):
    suffix = Path(upload.name).suffix
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(upload.getvalue())
        return action(path)


@st.cache_data(show_spinner=False, max_entries=64)
def inspect_upload(key: str, _upload) -> readers.FileInfo:
    return with_temp_file(_upload, lambda path: readers.inspect_file(path, _upload.name))


def available_models() -> list[str]:
    try:
        manifest = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return engine.models_for(engine.members_in_manifest(manifest))


def models_available() -> tuple[bool, str]:
    missing = setup_local.missing_weight_files(WEIGHTS)
    if missing:
        return False, (f"{len(missing)} weight files are missing from `{WEIGHTS}` (for example `{missing[0]}`). "
                       "Unzip all parts of the weight archive directly into that folder, or start the app with "
                       "`python app/launch.py`, which unpacks them.")
    if missing is None:
        if list(WEIGHTS.glob("*.zip")):
            return False, (f"The weight archives in `{WEIGHTS}` have not been unpacked yet. Start the app with "
                           "`python app/launch.py`, which unpacks them, or unzip them into that folder.")
        return False, (f"The trained model weights were not found in `{WEIGHTS}`. They will be released with the "
                       "code; see `weights/README.md`. Once they are in place, restart the app.")
    if not (UPSTREAM / "sslearning").exists():
        return False, (f"The HARNet5 architecture code was not found in `{UPSTREAM}`. Start the app with "
                       "`python app/launch.py`, which fetches it, or clone it as described in `app/README.md`.")
    return True, ""


def numeric_preview(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        values = pd.to_numeric(out[column], errors="coerce")
        if values.notna().all():
            out[column] = values.round(4)
    return out


def group_card(group: str, value: str, sub: str, text: str = "") -> str:
    return (f"<div class='group-card' style='border-top:4px solid {COLORS[group]}'>"
            f"<div class='code'><span class='swatch' style='background:{COLORS[group]}'></span>{group}</div>"
            f"<div class='label'>{LABELS[group]}</div>"
            + (f"<div class='value'>{value}</div>" if value else "")
            + (f"<div class='sub'>{sub}</div>" if sub else "")
            + (f"<div class='text'>{text}</div>" if text else "") + "</div>")


# ----------------------------------------------------------------------------- sidebar
config = engine.model_config()
st.sidebar.title("Toddler activity segmenter")
st.sidebar.caption("Four activity groups from a hip-worn accelerometer, every 0.5 s.")

st.sidebar.subheader("1  Add recordings")
uploads = st.sidebar.file_uploader(
    "ActiGraph .gt3x, ActiLife RAW .csv, other .csv/.txt, Excel or .npy",
    type=[s.lstrip(".") for s in readers.SUPPORTED_SUFFIXES], accept_multiple_files=True,
    help="Raw acceleration (X, Y, Z) from a hip-worn accelerometer. Files are processed on this computer only.")
st.sidebar.caption("🔒 Files are processed on this computer and are not uploaded anywhere.")

file_settings: dict[str, tuple] = {}
if uploads:
    st.sidebar.subheader("2  Check file settings")
    for upload in uploads:
        key = file_key(upload)
        try:
            info = inspect_upload(key, upload)
        except Exception as error:  # noqa: BLE001 - shown to the user
            st.sidebar.error(f"**{upload.name}**: {error}")
            continue
        expected_ready = not (info.needs_columns or info.needs_sampling_rate)
        box = st.sidebar.expander(upload.name, expanded=not expected_ready)
        with box:
            fmt = {"gt3x": "ActiGraph .gt3x", "actilife_csv": "ActiLife RAW export", "csv": "Text table",
                   "excel": "Excel table", "npy": "NumPy array"}[info.format]
            st.caption(f"Format: {fmt}" + (f" · device {info.device.get('device', info.device.get('device_type', ''))}"
                                           if info.device else ""))
            options = readers.ReadOptions()
            if info.format not in ("gt3x",):
                if info.columns:
                    choices = info.columns
                    guess = info.xyz_columns or (None, None, None)
                    cols = st.columns(3)
                    picked = []
                    for c, axis, g in zip(cols, "XYZ", guess):
                        picked.append(c.selectbox(axis, choices, index=choices.index(g) if g in choices else None,
                                                  key=f"{key}_{axis}", placeholder="column"))
                    options.xyz_columns = tuple(picked) if all(picked) and len(set(picked)) == 3 else None
                    time_choices = ["(none)"] + [c for c in choices if c not in picked]
                    options.time_column = st.selectbox(
                        "Time column (optional)", time_choices,
                        index=time_choices.index(info.time_column) if info.time_column in time_choices else 0,
                        key=f"{key}_time")
                rate = st.number_input("Sampling rate (Hz)", min_value=0.0, max_value=1000.0, step=10.0,
                                       value=float(info.sampling_rate) if info.sampling_rate else None,
                                       key=f"{key}_rate", placeholder="e.g. 100",
                                       help="Read from the file header or time column when available.")
                options.sampling_rate = rate or None
                options.units = st.selectbox("Units", ["auto", "g", "mg", "m/s2"], key=f"{key}_units",
                                             help="'auto' tells g, mg and m/s² apart from the size of gravity.")
            else:
                start_text = f" · start {info.start_time:%Y-%m-%d %H:%M:%S}" if info.start_time is not None else ""
                st.caption(f"Sampling rate {info.sampling_rate:g} Hz{start_text}")
            if info.preview is not None and info.format not in ("gt3x",):
                st.dataframe(numeric_preview(info.preview), hide_index=True, height=150)
            missing = []
            if info.format not in ("gt3x", "npy") and options.xyz_columns is None:
                missing.append("choose the X, Y and Z columns")
            if not options.sampling_rate and not (options.time_column and options.time_column != "(none)") \
                    and info.format != "gt3x":
                missing.append("enter the sampling rate")
            if missing:
                st.warning("To read this file, " + " and ".join(missing) + ".")
            else:
                st.success("Ready", icon="✅")
        file_settings[key] = (upload, info, options, not missing)

st.sidebar.subheader("3  Model")
runnable = available_models()
default_key = runnable[0] if runnable else config["default"]
model_key = default_key
st.sidebar.markdown(f"**{config['models'][default_key]['label']}**")
st.sidebar.caption(config["models"][default_key]["description"])
if runnable and default_key != config["default"]:
    st.sidebar.info(f"The recommended {config['models'][config['default']]['label'].lower()} needs model weights that "
                    "are not in the weights folder, so this model is used instead.")
with st.sidebar.expander("Advanced"):
    speed = st.radio("Speed", ["Standard", "Quick"], horizontal=True,
                     help="Standard averages the models of all 48 study folds (each trained with one child left "
                          f"out); Quick averages {QUICK_MODELS} of them and is several times faster.")
    device = st.selectbox("Run on", ["auto", "cpu", "cuda"], help="'auto' uses an NVIDIA GPU when one is available.")
    if len(runnable) > 1:
        model_key = st.selectbox("Model", runnable, format_func=lambda k: config["models"][k]["label"],
                                 help="The first model is recommended; the others are for comparison.")

ok, problem = models_available()
ready_files = [v for v in file_settings.values() if v[3]]
run = st.sidebar.button("Segment recordings", type="primary", use_container_width=True,
                        disabled=not (ok and ready_files))
if uploads and not ok:
    st.sidebar.error(problem)


# ----------------------------------------------------------------------------- run
if run:
    bank = get_bank(str(WEIGHTS), str(UPSTREAM), device)
    fold_count = None if speed == "Standard" else QUICK_MODELS
    results, errors = {}, []
    bar = st.progress(0.0, text="Starting…")
    for number, (upload, info, options, _) in enumerate(ready_files):
        share = 1 / len(ready_files)

        def progress(fraction, message, number=number, name=upload.name):
            bar.progress(min(1.0, (number + fraction) * share), text=f"{name}: {message}")

        try:
            bar.progress(number * share, text=f"{upload.name}: reading")
            recording = with_temp_file(upload, lambda path: readers.read_recording(path, info, options))
            segmentation = engine.segment(recording, bank, model_key, fold_count, progress)
            results[upload.name] = Result(recording, segmentation)
        except Exception as error:  # noqa: BLE001 - shown to the user
            errors.append(f"**{upload.name}**: {error}")
    bar.empty()
    st.session_state["results"] = results
    st.session_state["errors"] = errors

results: dict[str, Result] = st.session_state.get("results", {})
for message in st.session_state.get("errors", []):
    st.error(message)


# ----------------------------------------------------------------------------- welcome page
if not results:
    st.title("Toddler activity segmenter")
    st.markdown(
        "Upload raw accelerometer recordings from a **hip-worn ActiGraph** and the tool divides the whole signal "
        "into four activity groups, every 0.5 s. It combines three models trained on video-annotated free play "
        "of 48 toddlers: pretrained HARNet5 followed by MS-TCN++ (the best model of our study), MonoSelfPAB, "
        "and MS-TCN++ on raw acceleration.")
    if not ok:
        st.warning(problem)
    st.subheader("The four activity groups")
    cols = st.columns(4)
    for c, g in zip(cols, GROUPS):
        c.markdown(group_card(g, "", "", f"{DEFINITIONS[g]}<br><span style='color:#666'>Includes: {EXAMPLES[g]}.</span>"),
                   unsafe_allow_html=True)
    st.caption("The groups are defined by observed posture and movement, not by measured energy expenditure.")
    left, right = st.columns(2)
    with left:
        st.subheader("How to use it")
        st.markdown(
            "1. Add one or more recordings in the sidebar.\n"
            "2. Check the sampling rate and columns (filled in automatically when the file says).\n"
            "3. Press **Segment recordings**. You get a color-coded timeline of the whole recording, minutes in "
            "each group, bouts, a minute-by-minute view, data checks and downloadable tables and reports.")
    with right:
        st.subheader("What the model was built for")
        st.markdown(
            "- ActiGraph wGT3X-BT on the **hip**, recording at 100 Hz\n"
            "- Toddlers enrolled at **10–15 months** of age\n"
            "- Supervised **free play** sessions of about 20 minutes\n"
            "- In leave-one-child-out validation the combined model reached a mean macro-F1 of 0.778 "
            "(per-group F1 0.77–0.79) and estimated the time in each group with a mean absolute error of "
            "0.75 min per group in sessions of about 20 minutes.\n\n"
            "Sleep, non-wear, car seats and strollers were not part of the training data, and other ages, "
            "devices or wear sites have not been tested.")
    st.stop()


# ----------------------------------------------------------------------------- results
names = list(results)
view = names[0]
if len(names) > 1:
    view = st.selectbox("Recording", names + ["All recordings"], index=0)

if view == "All recordings":
    st.title("All recordings")
    table = pd.DataFrame([r.summary_row() for r in results.values()])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("Download this table (CSV)", table.to_csv(index=False), "summary_all_recordings.csv",
                       "text/csv")
    st.download_button("Download all results (ZIP)", zip_results(list(results.values())), "toddler_segmenter_results.zip",
                       "application/zip")
    st.stop()

result = results[view]
recording, segmentation = result.recording, result.segmentation
start = recording.start_time
st.title(recording.name)
meta = [f"Start {start:%Y-%m-%d %H:%M:%S}" if start is not None else "Start time unknown",
        f"{result.overview['recording_minutes']:.1f} min recorded",
        f"{result.overview['classified_minutes']:.1f} min classified",
        f"{recording.sampling_rate:g} Hz",
        f"{segmentation.model_label} · average of {segmentation.fold_count} models"]
st.markdown(f"<div class='meta'>{' · '.join(meta)}</div>", unsafe_allow_html=True)
warnings = [c for c in result.checks if c.level in ("warn", "error")]
if warnings:
    st.warning("Check before using these results: " + "; ".join(c.title for c in warnings) +
               ". See the **Data checks** tab.")

totals = result.totals.set_index("group")
cols = st.columns(4)
for c, g in zip(cols, GROUPS):
    r = totals.loc[g]
    median = f" · median {r.median_bout_s:.0f} s" if r.bouts else ""
    c.markdown(group_card(g, f"{r.minutes:.1f} min", f"{r.percent_of_classified_time:.0f}% of classified time<br>"
                          f"{int(r.bouts)} bouts{median}"), unsafe_allow_html=True)

timeline, minute_tab, bout_tab, checks_tab, downloads = st.tabs(
    ["Timeline", "Minute by minute", "Bouts", "Data checks", "Downloads"])

with timeline:
    choice = st.radio("Signal", ["Vector magnitude", "X, Y and Z"], horizontal=True, label_visibility="collapsed")
    figure = plots.segmented_signal(recording, segmentation.predictions, result.bouts,
                                    signal="xyz" if choice == "X, Y and Z" else "magnitude")
    st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})
    st.caption("Drag across the chart to zoom in, double-click to see the whole recording. Hover over the timeline "
               "for each bout and over the certainty line for all four group probabilities (the dashed line marks "
               f"{UNCERTAIN:g}, below which a prediction is counted as uncertain). Click a group in the legend to hide it.")
    st.plotly_chart(plots.composition_bar(result.totals), use_container_width=True, config={"displayModeBar": False})
    st.caption(f"Share of classified time in each group. Certainty is the highest of the four group probabilities; "
               f"{result.overview['uncertain_percent']:.0f}% of classified time had certainty below {UNCERTAIN:.1f}.")

with minute_tab:
    st.plotly_chart(plots.minute_chart(result.minutes, start), use_container_width=True,
                    config={"displaylogo": False})
    st.dataframe(result.minutes_table().round(1), hide_index=True, use_container_width=True)

with bout_tab:
    left, right = st.columns([2, 1])
    chosen = left.multiselect("Groups", GROUPS, default=GROUPS)
    shortest = right.number_input("Shortest bout to show (s)", min_value=0.0, value=0.0, step=1.0)
    table = result.bouts_table()
    table = table[table["group"].isin(chosen) & (table["duration_s"] >= shortest)]
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("A bout is a run of consecutive 0.5-s predictions in the same group. No smoothing is applied, so "
               "very short bouts are kept as predicted.")

with checks_tab:
    icons = {"ok": "✅", "info": "ℹ️", "warn": "⚠️", "error": "⛔"}
    for check in result.checks:
        st.markdown(f"<div class='check'>{icons[check.level]} <b>{check.title}</b> — {check.detail}</div>",
                    unsafe_allow_html=True)

with downloads:
    stem = result.stem
    st.markdown("**This recording**")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Predictions every 0.5 s (CSV)", result.predictions_table().to_csv(index=False),
                       f"{stem}_predictions.csv", "text/csv", use_container_width=True)
    c2.download_button("Bouts (CSV)", result.bouts_table().to_csv(index=False), f"{stem}_bouts.csv", "text/csv",
                       use_container_width=True)
    c3.download_button("Minute by minute (CSV)", result.minutes_table().to_csv(index=False), f"{stem}_per_minute.csv",
                       "text/csv", use_container_width=True)
    c4.download_button("Report (HTML)", result.html_report(), f"{stem}_report.html", "text/html",
                       use_container_width=True)
    if len(results) > 1:
        st.markdown("**All recordings**")
        st.download_button("All results (ZIP)", zip_results(list(results.values())), "toddler_segmenter_results.zip",
                           "application/zip")
    st.caption("Columns: time_s is seconds from the start of the recording (timestamp gives the clock time when "
               "known); prob_* are the four group probabilities; group is the predicted group; certainty is the "
               "highest probability.")
