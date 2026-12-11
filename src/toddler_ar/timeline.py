"""Continuous label mapping and anti-aliased accelerometer resampling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class ResampledTimeline:
    accel: np.ndarray
    fine_labels: np.ndarray
    behavior_labels: np.ndarray
    transient_labels: np.ndarray
    valid_mask: np.ndarray
    source_indices: np.ndarray


def build_lookup_arrays(
    fine_to_class: Mapping[int, int | None],
    transient_fine_ids: set[int],
    max_fine_id: int = 23,
    unknown_label: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense fine-ID lookup arrays for behavior and transient targets."""

    behavior = np.full(max_fine_id + 1, unknown_label, dtype=np.int8)
    transient = np.full(max_fine_id + 1, unknown_label, dtype=np.int8)
    for fine_id in range(max_fine_id + 1):
        class_id = fine_to_class.get(fine_id)
        if class_id is None:
            continue
        behavior[fine_id] = int(class_id)
        transient[fine_id] = int(fine_id in transient_fine_ids)
    return behavior, transient


def map_fine_labels(
    fine_labels: np.ndarray,
    behavior_lookup: np.ndarray,
    transient_lookup: np.ndarray,
    unknown_label: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map fine labels while preserving unknown/excluded observations."""

    fine_labels = np.asarray(fine_labels, dtype=np.int64).reshape(-1)
    behavior = np.full(len(fine_labels), unknown_label, dtype=np.int8)
    transient = np.full(len(fine_labels), unknown_label, dtype=np.int8)
    in_lookup = (fine_labels >= 0) & (fine_labels < len(behavior_lookup))
    behavior[in_lookup] = behavior_lookup[fine_labels[in_lookup]]
    transient[in_lookup] = transient_lookup[fine_labels[in_lookup]]
    valid = behavior != unknown_label
    return behavior, transient, valid


def target_source_indices(
    n_source: int,
    source_hz: float,
    target_hz: float,
    n_target: int,
) -> np.ndarray:
    """Return source samples located at the exact target-grid timestamps."""

    target_times = np.arange(n_target, dtype=np.float64) / float(target_hz)
    indices = np.rint(target_times * float(source_hz)).astype(np.int64)
    return np.clip(indices, 0, max(n_source - 1, 0))


def resample_continuous_timeline(
    accel: np.ndarray,
    fine_labels: np.ndarray,
    source_hz: float,
    target_hz: float,
    behavior_lookup: np.ndarray,
    transient_lookup: np.ndarray,
    unknown_label: int = -1,
) -> ResampledTimeline:
    """Anti-alias XYZ and align categorical targets by timestamp.

    `scipy.signal.resample_poly` applies a zero-phase low-pass FIR filter before
    decimation. Categorical labels are never passed through that filter; they
    are sampled from the original timeline at the output timestamps.
    """

    accel = np.asarray(accel, dtype=np.float64)
    fine_labels = np.asarray(fine_labels, dtype=np.int64).reshape(-1)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError(f"Expected acceleration shape (N, 3), got {accel.shape}")
    if len(accel) != len(fine_labels):
        raise ValueError("Acceleration and fine-label lengths differ")
    if len(accel) == 0:
        raise ValueError("Cannot resample an empty timeline")
    if not np.isfinite(accel).all():
        raise ValueError("Acceleration contains nonfinite values")
    if source_hz <= 0 or target_hz <= 0:
        raise ValueError("Sampling rates must be positive")

    ratio = Fraction(float(target_hz) / float(source_hz)).limit_denominator(10_000)
    resampled = resample_poly(
        accel,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
        window=("kaiser", 5.0),
        padtype="line",
    ).astype(np.float32, copy=False)
    source_indices = target_source_indices(
        n_source=len(accel),
        source_hz=source_hz,
        target_hz=target_hz,
        n_target=len(resampled),
    )
    fine_target = fine_labels[source_indices].astype(np.int16, copy=False)
    behavior, transient, valid = map_fine_labels(
        fine_target,
        behavior_lookup,
        transient_lookup,
        unknown_label=unknown_label,
    )
    return ResampledTimeline(
        accel=resampled,
        fine_labels=fine_target,
        behavior_labels=behavior,
        transient_labels=transient,
        valid_mask=valid,
        source_indices=source_indices,
    )
