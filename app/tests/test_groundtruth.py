import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toddler_segmenter import activities, engine, groundtruth, readers
from toddler_segmenter.report import Result
from toddler_ar.sequence_evaluation import run_length_segments
from toddler_ar.sequence_evaluation import segment_f1_counts as paper_segment_f1

GROUPS = engine.GROUPS
REPOSITORY = Path(__file__).resolve().parents[2]
RATE, SECONDS = 100, 60
ACTS = (["sitting"] * 1500 + ["Stand-to-sit"] * 100 + ["standing"] * 1000 + ["walking"] * 1200 + ["falling"] * 100
        + [""] * 300 + ["carried by adult"] * 1000 + ["cruising"] * 800)
START = pd.Timestamp("2024-11-04 09:00:00")


def signal(n, seed=0):
    return np.array([-0.5, -0.8, 0.2]) + np.random.default_rng(seed).normal(0, 0.05, (n, 3))


@pytest.fixture()
def labelled(tmp_path):
    n = RATE * SECONDS
    times = (START + pd.to_timedelta(np.arange(n) / RATE, unit="s")).strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    x = signal(n)
    path = tmp_path / "labelled.csv"
    pd.DataFrame({"timestamp": times, "x": x[:, 0], "y": x[:, 1], "z": x[:, 2], "Activity": ACTS}).to_csv(path, index=False)
    return path


def fake_result(recording, reference, flip_every=7):
    centres = np.arange(2.5, recording.duration_seconds - 2.5 + 1e-9, 0.5)
    truth = [activities.interpret(recording.labels[int(round(c * RATE))] or None)[1] if recording.labels is not None
             else None for c in centres]
    predicted = np.array([g or "SED" for g in truth], dtype=object)
    predicted[::flip_every] = "MVPA"
    frame = pd.DataFrame(np.full((len(centres), 4), 0.25), columns=[f"prob_{g}" for g in GROUPS])
    frame.insert(0, "time_s", centres)
    frame["group"], frame["certainty"] = predicted, 0.6
    segmentation = engine.Segmentation(frame, "harnet5_mstcnpp", "test", 8, "cpu", [(0.0, recording.duration_seconds)])
    return Result(recording, segmentation, reference)


def test_activity_names_codes_and_groups():
    expect = {"Sitting": "SED", "sit-to-stand": "LPA", "Stand up (sit to stand)": "LPA", "stand to sit": "LPA",
              "pushed on toy": "SED", "held by adult": "SED", "walking": "MVPA", "supported walking": "MVPA",
              "picked up": "CARRIED", "Set down": "CARRIED", "SED": "SED", "Light": "LPA", "mvpa": "MVPA",
              "NVM": "CARRIED", "16": "SED", "21": "LPA", "0": "CARRIED", "falling": None, "4": None, "-1": None,
              "cruising": None}
    for label, group in expect.items():
        assert activities.interpret(activities.clean(label))[1] == group, label
    assert activities.interpret("falling")[2] == activities.STATUS_EXCLUDED
    assert activities.interpret("cruising")[2] == activities.STATUS_UNKNOWN
    assert activities.interpret(None)[2] == activities.STATUS_MISSING
    assert activities.interpret("2", activities.NUMERIC_GROUP)[1] == "LPA"
    assert activities.default_numeric_scheme(["0", "1", "3"]) == activities.NUMERIC_GROUP
    assert activities.default_numeric_scheme(["16", "21", "0"]) == activities.NUMERIC_ACTIVITY
    assert len([a for a in activities.ACTIVITIES.values() if a[1]]) == 23


def test_label_column_is_read_with_the_samples(labelled):
    info = readers.inspect_file(labelled)
    assert info.label_column == "Activity"
    counts = readers.scan_label_column(labelled, info, "Activity")
    assert counts["sitting"] == 1500 and counts[""] == 300
    recording = readers.read_recording(labelled, info)
    assert recording.labels[0] == "sitting" and recording.labels[-1] == "cruising" and len(recording.labels) == 6000
    assert recording.time_kind == "clock" and recording.start_time == START
    none = readers.read_recording(labelled, info, readers.ReadOptions(label_column="(none)"))
    assert none.labels is None


def test_label_column_found_by_its_values_and_kept_through_gaps(tmp_path):
    n = 3000
    x = signal(n)
    frame = pd.DataFrame({"t": np.arange(n) / 50, "ax": x[:, 0], "ay": x[:, 1], "az": x[:, 2],
                          "what": ["sitting"] * 1000 + ["walk"] * 2000})
    frame = frame.drop(frame.index[1000:1100])  # 2-s gap
    path = tmp_path / "gap.csv"
    frame.to_csv(path, index=False)
    info = readers.inspect_file(path)
    assert info.label_column == "what"
    recording = readers.read_recording(path, info)
    assert len(recording.labels) == n and recording.labels[1050] is None and recording.labels[1100] == "walk"
    assert recording.time_kind == "elapsed"


def test_all_label_sources_give_the_same_comparison(labelled, tmp_path):
    recording = readers.read_recording(labelled, readers.inspect_file(labelled))
    embedded = fake_result(recording, groundtruth.from_recording(recording))
    reference = embedded.comparison.metrics

    # A time for each label: clock times without a date, every 0.25 s.
    t = np.arange(0, SECONDS, 0.25)
    labels = [recording.labels[int(round(s * RATE))] for s in t]
    clock = (START + pd.to_timedelta(t, unit="s")).strftime("%H:%M:%S.%f").str[:-3]
    pd.DataFrame({"Time": clock, "Label": labels}).to_csv(tmp_path / "times.csv", index=False)
    # Labelled bouts in seconds from the start (Excel).
    bouts, start = [], 0
    for i in range(1, len(recording.labels) + 1):
        if i == len(recording.labels) or recording.labels[i] != recording.labels[start]:
            bouts.append((start / RATE, i / RATE, recording.labels[start]))
            start = i
    pd.DataFrame(bouts, columns=["Start (s)", "End (s)", "Behaviour"]).to_excel(tmp_path / "bouts.xlsx", index=False)
    # Study activity codes, one per sample, no times.
    codes = {name: code for code, (name, _) in activities.ACTIVITIES.items()}
    code_of = {"sitting": 16, "Stand-to-sit": 15, "standing": 21, "walking": 23, "falling": 4, "": -1,
               "carried by adult": 0, "cruising": 99}
    assert codes["walk"] == 23
    pd.DataFrame({"y_orig": [code_of[a] for a in ACTS]}).to_csv(tmp_path / "codes.csv", index=False)

    layouts = {"times.csv": "timestamps", "bouts.xlsx": "bouts", "codes.csv": "rows"}
    for name, layout in layouts.items():
        ref = groundtruth.inspect_reference(tmp_path / name)
        assert ref.layout == layout and ref.label_column
        result = fake_result(recording, groundtruth.from_file(ref, recording))
        for key in ("compared_timestamps", "accuracy", "macro_f1", "segment_f1_50", "edit"):
            assert result.comparison.metrics[key] == pytest.approx(reference[key]), (name, key)
    assert embedded.comparison.metrics["compared_timestamps"] < len(embedded.segmentation.predictions)


def test_labels_that_do_not_line_up_are_reported(labelled, tmp_path):
    recording = readers.read_recording(labelled, readers.inspect_file(labelled))
    late = (START + pd.Timedelta(hours=3) + pd.to_timedelta(np.arange(100), unit="s")).astype(str)
    pd.DataFrame({"time": late, "label": "sitting"}).to_csv(tmp_path / "late.csv", index=False)
    with pytest.raises(readers.FileReadError, match="do not overlap"):
        groundtruth.from_file(groundtruth.inspect_reference(tmp_path / "late.csv"), recording)
    recording.start_time = None
    pd.DataFrame({"time": late, "label": "sitting"}).to_csv(tmp_path / "clock.csv", index=False)
    with pytest.raises(readers.FileReadError, match="start time of the recording is unknown"):
        groundtruth.from_file(groundtruth.inspect_reference(tmp_path / "clock.csv"), recording)
    pd.DataFrame({"label": ["sitting"] * 10}).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(readers.FileReadError, match="one label per sample"):
        groundtruth.from_file(groundtruth.inspect_reference(tmp_path / "short.csv"), recording)


def test_metrics_match_the_paper_evaluation():
    spec = importlib.util.spec_from_file_location("s140", REPOSITORY / "scripts" / "140_retained_temporal_evaluation.py")
    s140 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s140)
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = int(rng.integers(50, 600))
        y = np.repeat(rng.integers(0, 4, n // 7 + 1), 7)[:n]
        p = y.copy()
        flip = rng.random(n) < rng.uniform(0, 0.5)
        p[flip] = rng.integers(0, 4, flip.sum())
        centre = 125 + 25 * np.arange(n)
        centre[int(rng.integers(1, n)):] += 25 * int(rng.integers(2, 40))  # a gap
        expected = s140.metrics(pd.DataFrame({"center_sample_50hz": centre, "block_id": 0, "y_true": y}), p)
        predictions = pd.DataFrame({"time_s": centre / 50.0, "group": np.array(GROUPS)[p]})
        got = groundtruth.compare(predictions, np.array(GROUPS, dtype=object)[y], {g: g for g in GROUPS}).metrics
        for key in ("macro_f1", "accuracy", "segment_f1_10", "segment_f1_25", "segment_f1_50", "edit"):
            assert got[key] == pytest.approx(expected[key], abs=1e-12), key
        assert got["minutes_mae"] == pytest.approx(expected["macro_mae_min"], abs=1e-12)


def test_fast_segment_f1_equals_the_paper_version():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(20, 300))
        y = np.repeat(rng.integers(0, 4, n // 5 + 1), 5)[:n]
        p = y.copy()
        flip = rng.random(n) < rng.uniform(0, 0.4)
        p[flip] = rng.integers(0, 4, flip.sum())
        blocks = [(0, n // 2), (n // 2, n)]
        a, b = run_length_segments(y, blocks), run_length_segments(p, blocks)
        for threshold in (0.1, 0.25, 0.5):
            assert groundtruth.segment_f1_counts(a, b, threshold) == paper_segment_f1(a, b, threshold)


def test_result_tables_mapping_and_report(labelled):
    recording = readers.read_recording(labelled, readers.inspect_file(labelled))
    result = fake_result(recording, groundtruth.from_recording(recording))
    table = result.label_table().set_index("label")
    assert table.loc["falling", "status"] == activities.STATUS_EXCLUDED
    assert table.loc["cruising", "group"] == activities.NOT_COMPARED
    assert table.loc["Stand-to-sit", "group"] == "LPA"
    before = result.comparison.metrics["compared_timestamps"]
    cruising = int(round(table.loc["cruising", "minutes"] * 120))  # 0.5-s timestamps
    result.mapping["cruising"] = "MVPA"  # the user assigns an unrecognized label
    assert cruising > 0 and result.comparison.metrics["compared_timestamps"] == before + cruising
    predictions = result.predictions_table()
    assert {"reference_label", "reference_group"} <= set(predictions.columns)
    row = result.summary_row()
    assert 0 < row["reference_macro_f1"] <= 1 and row["reference_compared_min"] > 0
    assert "Comparison with reference labels" in result.html_report()
    assert result.details()["reference"]["metrics"]["compared_timestamps"] == before + cruising


def test_label_column_names_do_not_look_like_activity_counts(tmp_path):
    n = 500
    x = signal(n)
    path = tmp_path / "rec.csv"
    pd.DataFrame({"x": x[:, 0], "y": x[:, 1], "z": x[:, 2], "activity": ["walk"] * n}).to_csv(path, index=False)
    info = readers.inspect_file(path)
    assert info.label_column == "activity" and info.xyz_columns == ("x", "y", "z")


def test_one_row_per_change_of_activity(labelled, tmp_path):
    recording = readers.read_recording(labelled, readers.inspect_file(labelled))
    rows = "time,activity\n09:00:00,sitting\n09:00:15,standing\n09:00:40,walking\n09:00:41,standing\n"
    (tmp_path / "changes.csv").write_text(rows)
    reference = groundtruth.from_file(groundtruth.inspect_reference(tmp_path / "changes.csv"), recording)
    got = reference.at(np.array([1.0, 14.5, 15.0, 39.9, 40.5, 41.5, 52.0, 59.0]))
    assert list(got) == ["sitting", "sitting", "standing", "standing", "walking", "standing", "standing", None]
