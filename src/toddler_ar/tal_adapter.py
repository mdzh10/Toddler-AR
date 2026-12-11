"""Adapter from the validated toddler timeline to Bock et al.'s TAL format.

The upstream ``tal_for_har`` code consumes one ``.npy`` feature sequence per
continuous recording plus ActivityNet-style temporal annotations.  This module
keeps that contract while ensuring annotation gaps never become a background
activity and never leak sensor samples across a gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


CLASS_NAMES: tuple[str, ...] = (
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
)
LABEL_DICT: dict[str, int] = {name: index for index, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class TalBlock:
    """One contiguous, fully annotated sequence passed to a TAL model."""

    key: str
    subject_id: str
    source_start: int
    source_end_exclusive: int
    acceleration: np.ndarray
    labels: np.ndarray
    features: np.ndarray
    window_starts: np.ndarray
    annotations: tuple[dict[str, object], ...]

    @property
    def duration_seconds(self) -> float:
        return float(len(self.labels) / 50.0)


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open intervals covering every contiguous True run."""

    values = np.asarray(mask, dtype=bool).reshape(-1)
    if values.size == 0:
        return []
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    bounds = np.concatenate(([0], changes, [values.size]))
    return [
        (int(start), int(end))
        for start, end in zip(bounds[:-1], bounds[1:])
        if values[start]
    ]


def sliding_window_starts(length: int, window: int = 50, stride: int = 25) -> np.ndarray:
    """Return all full-window starts, including an exactly aligned last window."""

    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    if length < window:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, length - window + 1, stride, dtype=np.int64)


def vectorize_xyz_windows(
    acceleration: np.ndarray,
    *,
    window: int = 50,
    stride: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Create the repository's axis-major flattened inertial representation."""

    xyz = np.asarray(acceleration, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected (samples, 3) XYZ input, got {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError("Acceleration contains nonfinite values")
    starts = sliding_window_starts(len(xyz), window=window, stride=stride)
    if starts.size == 0:
        return np.empty((0, window * 3), dtype=np.float32), starts
    windows = np.stack([xyz[start : start + window] for start in starts])
    features = windows.transpose(0, 2, 1).reshape(len(starts), window * 3)
    return np.ascontiguousarray(features, dtype=np.float32), starts


def labels_to_annotations(
    labels: np.ndarray,
    *,
    sampling_hz: float = 50.0,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> tuple[dict[str, object], ...]:
    """Convert exhaustive sample labels to exact half-open activity bouts."""

    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if y.size == 0:
        return tuple()
    if np.any((y < 0) | (y >= len(class_names))):
        raise ValueError("A TAL block contains an unknown or out-of-range label")
    changes = np.flatnonzero(y[1:] != y[:-1]) + 1
    bounds = np.concatenate(([0], changes, [y.size]))
    annotations: list[dict[str, object]] = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        label_id = int(y[start])
        start_seconds = float(start / sampling_hz)
        end_seconds = float(end / sampling_hz)
        annotations.append(
            {
                "all-segments": None,
                "agreement": None,
                "label": class_names[label_id],
                "length": end_seconds - start_seconds,
                "coverage": (end_seconds - start_seconds) / (y.size / sampling_hz),
                "context-distance": None,
                "segment": [start_seconds, end_seconds],
                "segment (frames)": [float(start), float(end)],
                "label_id": label_id,
                "context-size": None,
            }
        )
    count = len(annotations)
    return tuple({**annotation, "num-instances": count} for annotation in annotations)


def build_tal_blocks(
    subject_id: str,
    acceleration: np.ndarray,
    labels: np.ndarray,
    valid_mask: np.ndarray,
    *,
    sampling_hz: int = 50,
    window_samples: int = 50,
    stride_samples: int = 25,
) -> tuple[list[TalBlock], dict[str, int]]:
    """Split a subject at annotation gaps and vectorize each eligible block."""

    if sampling_hz != 50:
        raise ValueError("The raw toddler TAL adapter is frozen at 50 Hz")
    xyz = np.asarray(acceleration, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
    if xyz.shape != (y.size, 3) or valid.size != y.size:
        raise ValueError("Acceleration, labels, and validity mask are misaligned")
    valid &= (y >= 0) & (y < len(CLASS_NAMES))

    blocks: list[TalBlock] = []
    skipped_samples = 0
    for block_index, (start, end) in enumerate(contiguous_true_runs(valid)):
        block_xyz = xyz[start:end]
        block_labels = y[start:end]
        features, window_starts = vectorize_xyz_windows(
            block_xyz, window=window_samples, stride=stride_samples
        )
        if features.shape[0] == 0:
            skipped_samples += end - start
            continue
        key = f"subject_{subject_id}_block_{block_index:03d}_{start}_{end}"
        blocks.append(
            TalBlock(
                key=key,
                subject_id=str(subject_id),
                source_start=start,
                source_end_exclusive=end,
                acceleration=np.ascontiguousarray(block_xyz),
                labels=np.ascontiguousarray(block_labels),
                features=features,
                window_starts=window_starts,
                annotations=labels_to_annotations(
                    block_labels, sampling_hz=float(sampling_hz)
                ),
            )
        )
    return blocks, {
        "valid_samples": int(valid.sum()),
        "exported_samples": int(sum(len(block.labels) for block in blocks)),
        "skipped_short_block_samples": int(skipped_samples),
        "blocks": len(blocks),
        "features": int(sum(len(block.features) for block in blocks)),
    }


def annotation_database_entry(block: TalBlock, subset: str) -> dict[str, object]:
    """Create one repository-compatible ActivityNet database record."""

    if subset not in {"Training", "Validation", "Testing"}:
        raise ValueError(f"Unsupported subset: {subset}")
    return {
        "subset": subset,
        "duration": block.duration_seconds,
        "fps": 50,
        "annotations": list(block.annotations),
        "subject_id": block.subject_id,
        "source_start_sample": block.source_start,
        "source_end_sample_exclusive": block.source_end_exclusive,
    }


def reconstruct_annotation_labels(
    annotations: Iterable[Mapping[str, object]],
    n_samples: int,
    *,
    sampling_hz: int = 50,
) -> np.ndarray:
    """Reconstruct sample labels for an exact adapter round-trip audit."""

    reconstructed = np.full(n_samples, -1, dtype=np.int64)
    for annotation in annotations:
        segment = annotation["segment"]
        if not isinstance(segment, (list, tuple)) or len(segment) != 2:
            raise ValueError("Malformed segment")
        start = int(round(float(segment[0]) * sampling_hz))
        end = int(round(float(segment[1]) * sampling_hz))
        reconstructed[start:end] = int(annotation["label_id"])
    return reconstructed


def write_sensor_csv(path: Path, block: TalBlock) -> None:
    """Write the sensor file expected by the upstream frame-level evaluator."""

    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(block.acceleration, columns=["x", "y", "z"])
    frame.insert(0, "subject_id", block.subject_id)
    frame["label"] = [CLASS_NAMES[int(value)] for value in block.labels]
    frame.to_csv(path, index=False)
