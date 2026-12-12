"""Checks of a recording before and after segmentation, written for the person using the tool."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .readers import Recording

# Range of the per-axis medians (g) of the 48 study recordings (ActiGraph wGT3X-BT on the hip, axes as
# in the study files): X -0.73 to 0.63, Y -0.96 to 0.01, Z -0.01 to 0.68, each widened by 0.15 g.
# A recording whose median lies outside gets a warning (e.g. a device worn upside down has Y near +1 g).
STUDY_AXIS_MEDIANS: dict[str, tuple[float, float]] | None = {"X": (-0.88, 0.78), "Y": (-1.11, 0.16), "Z": (-0.16, 0.83)}


@dataclass
class Check:
    level: str  # ok, info, warn, error
    title: str
    detail: str


def check_recording(recording: Recording) -> list[Check]:
    checks: list[Check] = []
    rate = recording.sampling_rate
    minutes = recording.duration_seconds / 60
    usable = recording.valid.mean() if len(recording.valid) else 0.0

    # Sampling rate
    if rate == 100:
        checks.append(Check("ok", "Sampling rate 100 Hz", "Same as the study recordings."))
    elif rate >= 50:
        checks.append(Check("ok", f"Sampling rate {rate:g} Hz",
                            "The signal is resampled to 50 Hz, as in the study (which recorded at 100 Hz)."))
    elif rate >= 25:
        checks.append(Check("warn", f"Sampling rate {rate:g} Hz",
                            "Below the 50 Hz the models use. The signal is upsampled to 50 Hz; the models were "
                            "trained on 100 Hz recordings, so accuracy at this rate has not been tested."))
    else:
        checks.append(Check("error", f"Sampling rate {rate:g} Hz",
                            "Too low for these models (at least 25 Hz is needed)."))

    # Length
    if recording.duration_seconds < 10:
        checks.append(Check("error", "Recording too short", "At least 10 s of data are needed."))
    elif minutes > 180:
        checks.append(Check("warn", f"Long recording ({minutes / 60:.1f} h)",
                            "The models were developed on supervised free-play sessions of about 20 minutes. "
                            "Periods of sleep, non-wear, car seats or strollers were never seen in training."))
    else:
        checks.append(Check("ok", f"Length {minutes:.1f} min",
                            "Similar to the study sessions (about 20 minutes)." if minutes <= 90 else
                            "Longer than the study sessions (about 20 minutes)."))

    # Missing data
    if usable < 1:
        missing = (1 - usable) * recording.duration_seconds / 60
        checks.append(Check("info" if usable > 0.95 else "warn", f"{missing:.1f} min without data",
                            "Gaps, idle-sleep periods or unreadable rows are left out and shown as "
                            "'Not classified'. Each continuous stretch is segmented separately."))

    # Range: the models clip acceleration at +/-3 g, as in the study.
    xyz = recording.xyz[recording.valid]
    if len(xyz):
        beyond = float((np.abs(xyz) > 3.0).any(1).mean() * 100)
        if beyond > 1:
            checks.append(Check("info", f"{beyond:.1f}% of samples beyond ±3 g",
                                "Values beyond ±3 g are clipped, as in the study."))
        still = _still_minutes(recording)
        if still >= 1:
            checks.append(Check("warn", f"{still:.0f} min with almost no movement",
                                "Stretches of 60 s or more in which the device hardly moved. The models were not "
                                "trained on non-wear and will usually call such periods sedentary; check that the "
                                "device was worn."))
        checks.append(_orientation_check(xyz))

    for note in recording.notes:
        checks.append(Check("info", "Note", note))
    return checks


def _still_minutes(recording: Recording, window_seconds: float = 10.0, threshold_g: float = 0.004) -> float:
    """Minutes in runs of >= 60 s of 10-s windows whose every axis has SD below the threshold."""
    rate = recording.sampling_rate
    step = int(round(window_seconds * rate))
    n = len(recording.xyz) // step
    if n == 0:
        return 0.0
    blocks = recording.xyz[: n * step].reshape(n, step, 3)
    valid = recording.valid[: n * step].reshape(n, step).all(1)
    still = (blocks.std(axis=1) < threshold_g).all(1) & valid
    total, run = 0, 0
    for flag in np.r_[still, False]:
        if flag:
            run += 1
        else:
            if run * window_seconds >= 60:
                total += run
            run = 0
    return total * window_seconds / 60


def _orientation_check(xyz: np.ndarray) -> Check:
    medians = np.median(xyz[:: max(1, len(xyz) // 200000)], axis=0)
    text = ", ".join(f"{a} {m:+.2f} g" for a, m in zip("XYZ", medians))
    if STUDY_AXIS_MEDIANS is None:
        return Check("info", "Device orientation", f"Median acceleration per axis: {text}.")
    outside = [a for a, m in zip("XYZ", medians)
               if not (STUDY_AXIS_MEDIANS[a][0] <= m <= STUDY_AXIS_MEDIANS[a][1])]
    if not outside:
        return Check("ok", "Device orientation", f"Similar to the study recordings ({text}).")
    return Check("warn", "Device orientation differs from the study",
                 f"Median acceleration per axis: {text}. In the study recordings axis {', '.join(outside)} "
                 "lay elsewhere. The device may have been worn upside down or on another site, or the axes "
                 "may be in a different order; results may be less accurate.")
