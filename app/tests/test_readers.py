import numpy as np
import pandas as pd
import pytest

from toddler_segmenter import quality, readers

ACTILIFE_HEADER = """------------ Data File Created By ActiGraph wGT3XBT ActiLife v6.13.4 Firmware v1.9.2 date format M/d/yyyy at 100 Hz  Filter Normal -----------
Serial Number: MOS2E00000000
Start Time 10:15:30
Start Date 3/14/2024
Epoch Period (hh:mm:ss) 00:00:00
Download Time 12:00:00
Download Date 3/14/2024
Current Memory Address: 0
Current Battery Voltage: 4.10     Mode = 12
--------------------------------------------------
"""


def signal(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([-0.5, -0.8, 0.2]) + rng.normal(0, 0.05, (n, 3))


def test_actilife_csv(tmp_path):
    x = signal(3000)
    path = tmp_path / "rec.csv"
    with path.open("w") as f:
        f.write(ACTILIFE_HEADER + "Accelerometer X,Accelerometer Y,Accelerometer Z\n")
        np.savetxt(f, x, fmt="%.4f", delimiter=",")
    info = readers.inspect_file(path)
    assert info.format == "actilife_csv" and info.sampling_rate == 100
    assert info.start_time == pd.Timestamp("2024-03-14 10:15:30")
    assert info.xyz_columns == ("Accelerometer X", "Accelerometer Y", "Accelerometer Z")
    assert info.device["serial_number"] == "MOS2E00000000"
    rec = readers.read_recording(path, info)
    assert rec.xyz.shape == (3000, 3) and rec.valid.all() and rec.units == "g"
    np.testing.assert_allclose(rec.xyz, np.round(x, 4))


def test_actilife_csv_without_column_names(tmp_path):
    path = tmp_path / "rec.csv"
    with path.open("w") as f:
        f.write(ACTILIFE_HEADER)
        np.savetxt(f, signal(500), fmt="%.4f", delimiter=",")
    info = readers.inspect_file(path)
    assert info.xyz_columns is not None and info.header_row is None
    assert len(readers.read_recording(path, info).xyz) == 500


def test_generic_csv_with_time_gap_and_units(tmp_path):
    x = signal(4000) * readers.GRAVITY
    t = pd.date_range("2024-01-01 09:00:00", periods=4000, freq="20ms")  # 50 Hz
    frame = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%d %H:%M:%S.%f"), "ax": x[:, 0], "ay": x[:, 1], "az": x[:, 2]})
    frame = frame.drop(frame.index[1000:1500])  # 10 s gap
    path = tmp_path / "rec.csv"
    frame.to_csv(path, index=False)
    info = readers.inspect_file(path)
    assert info.xyz_columns == ("ax", "ay", "az") and info.time_column == "timestamp"
    rec = readers.read_recording(path, info)
    assert rec.sampling_rate == 50 and rec.units == "m/s2"
    assert len(rec.xyz) == 4000 and (~rec.valid).sum() == 500
    assert rec.start_time == pd.Timestamp("2024-01-01 09:00:00")
    assert abs(np.median(rec.xyz[rec.valid][:, 1]) + 0.8) < 0.01


def test_csv_needs_rate_and_columns(tmp_path):
    path = tmp_path / "rec.csv"
    pd.DataFrame(signal(200), columns=["a", "b", "c"]).to_csv(path, index=False)
    info = readers.inspect_file(path)
    assert info.needs_columns and info.needs_sampling_rate
    with pytest.raises(readers.FileReadError):
        readers.read_recording(path, info)
    rec = readers.read_recording(path, info, readers.ReadOptions(sampling_rate=100, xyz_columns=("a", "b", "c")))
    assert rec.sampling_rate == 100 and len(rec.xyz) == 200


def test_excel(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "rec.xlsx"
    pd.DataFrame(signal(300), columns=["X", "Y", "Z"]).to_excel(path, index=False)
    info = readers.inspect_file(path)
    assert info.format == "excel" and info.xyz_columns == ("X", "Y", "Z")
    rec = readers.read_recording(path, info, readers.ReadOptions(sampling_rate=100))
    assert rec.xyz.shape == (300, 3)


def test_milli_g(tmp_path):
    path = tmp_path / "rec.npy"
    np.save(path, signal(1000) * 1000)
    info = readers.inspect_file(path)
    rec = readers.read_recording(path, info, readers.ReadOptions(sampling_rate=100))
    assert rec.units == "mg" and abs(np.median(rec.xyz[:, 1]) + 0.8) < 0.01


def test_gt3x_if_reader_installed():
    pytest.importorskip("pygt3x")
    import os
    from pathlib import Path
    # ISM_Enabled.gt3x from the pygt3x repository (tests/resources)
    sample = Path(os.environ.get("PYGT3X_SAMPLE", "ISM_Enabled.gt3x"))
    if not sample.exists():
        pytest.skip("set PYGT3X_SAMPLE to pygt3x's tests/resources/ISM_Enabled.gt3x")
    info = readers.inspect_file(sample)
    rec = readers.read_recording(sample, info)
    assert info.sampling_rate == 30 and rec.idle is not None and rec.idle.any()
    assert not rec.valid[rec.idle].any()


def test_checks_flag_low_rate_and_stillness():
    rec = readers.Recording("x", np.tile([0.0, 0.0, 1.0], (30 * 200, 1)), 30.0, None, "npy", np.ones(30 * 200, bool))
    checks = {c.title.split(" ")[0]: c.level for c in quality.check_recording(rec)}
    assert checks["Sampling"] == "warn"
    assert any(c.level == "warn" and "movement" in c.title for c in quality.check_recording(rec))


def test_unsupported_suffix(tmp_path):
    path = tmp_path / "rec.json"
    path.write_text("{}")
    with pytest.raises(readers.FileReadError):
        readers.inspect_file(path)


def test_actilife_epoch_counts_file_is_refused(tmp_path):
    path = tmp_path / "counts.csv"
    header = ACTILIFE_HEADER.replace("at 100 Hz", "at 30 Hz").replace("00:00:00", "00:00:15")
    with path.open("w") as f:
        f.write(header + "Axis1,Axis2,Axis3,Steps,Lux,Inclinometer Off\n")
        for i in range(50):
            f.write(f"{120 + i},{80 + i},{200 + i},{i % 3},0,0\n")
    with pytest.raises(readers.FileReadError, match="activity-counts"):
        readers.inspect_file(path)


def test_counts_columns_without_header_are_refused(tmp_path):
    path = tmp_path / "counts.csv"
    pd.DataFrame({"Axis1": range(50), "Axis2": range(50), "Axis3": range(50), "Vector Magnitude": range(50)}).to_csv(
        path, index=False)
    with pytest.raises(readers.FileReadError, match="activity-counts"):
        readers.inspect_file(path)


def test_one_row_per_minute_is_refused(tmp_path):
    t = pd.date_range("2024-01-01 09:00", periods=60, freq="60s")
    x = signal(60)
    path = tmp_path / "epochs.csv"
    pd.DataFrame({"time": t.astype(str), "x": x[:, 0], "y": x[:, 1], "z": x[:, 2]}).to_csv(path, index=False)
    info = readers.inspect_file(path)
    with pytest.raises(readers.FileReadError, match="epoch-level"):
        readers.read_recording(path, info)


def test_time_stamps_rounded_to_seconds(tmp_path):
    n = 100 * 30  # 30 s at 100 Hz, time stamps with whole seconds only
    t = pd.Timestamp("2024-01-01 09:00:00") + pd.to_timedelta(np.arange(n) // 100, unit="s")
    x = signal(n)
    path = tmp_path / "rounded.csv"
    pd.DataFrame({"timestamp": t.astype(str), "x": x[:, 0], "y": x[:, 1], "z": x[:, 2]}).to_csv(path, index=False)
    rec = readers.read_recording(path, readers.inspect_file(path))
    assert rec.sampling_rate == 100 and len(rec.xyz) == n and rec.valid.all()


def test_orientation_check():
    upright = np.tile([-0.3, -0.85, 0.4], (3000, 1))
    upside_down = upright * np.array([1, -1, 1])
    level = {}
    for name, x in (("upright", upright), ("upside_down", upside_down)):
        rec = readers.Recording(name, x, 100.0, None, "npy", np.ones(len(x), bool))
        level[name] = [c.level for c in quality.check_recording(rec) if "orientation" in c.title.lower()][0]
    assert level == {"upright": "ok", "upside_down": "warn"}
