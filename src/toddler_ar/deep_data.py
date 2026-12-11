"""Leakage-safe data preparation for deep toddler HAR models."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


@dataclass(frozen=True)
class SubjectTimeline:
    subject_id: str
    acceleration: np.ndarray
    behaviour: np.ndarray
    transient: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class FrozenTimingSplit:
    outer_test_fold: int
    inner_validation_fold: int
    train_subjects: tuple[str, ...]
    validation_subjects: tuple[str, ...]
    outer_test_subjects: tuple[str, ...]


@dataclass(frozen=True)
class PreparationSummary:
    h5_load_seconds: float
    normalisation_seconds: float
    training_samples: int
    validation_samples: int
    axis_mean: tuple[float, float, float]
    axis_std: tuple[float, float, float]
    behaviour_counts: tuple[int, ...]
    transient_counts: tuple[int, ...]
    behaviour_weights: tuple[float, ...]
    transient_weights: tuple[float, ...]


def load_frozen_timing_split(
    outer_csv: Path,
    inner_csv: Path,
    outer_test_fold: int = 0,
    inner_validation_fold: int = 0,
) -> FrozenTimingSplit:
    outer_assignment: dict[str, int] = {}
    with outer_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            outer_assignment[str(row["subject_id"])] = int(row["outer_fold"])
    inner_assignment: dict[str, int] = {}
    with inner_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["outer_test_fold"]) == outer_test_fold:
                inner_assignment[str(row["subject_id"])] = int(row["inner_fold"])

    outer_test = tuple(
        sorted(subject for subject, fold in outer_assignment.items() if fold == outer_test_fold)
    )
    outer_training = set(outer_assignment).difference(outer_test)
    if outer_training != set(inner_assignment):
        raise ValueError("Inner-fold subjects do not equal the outer-training complement")
    validation = tuple(
        sorted(
            subject
            for subject, fold in inner_assignment.items()
            if fold == inner_validation_fold
        )
    )
    training = tuple(sorted(outer_training.difference(validation)))
    if set(training) & set(validation) or set(training) & set(outer_test):
        raise ValueError("Subject leakage detected in timing split")
    if set(validation) & set(outer_test):
        raise ValueError("Validation/test subject leakage detected")
    return FrozenTimingSplit(
        outer_test_fold=outer_test_fold,
        inner_validation_fold=inner_validation_fold,
        train_subjects=training,
        validation_subjects=validation,
        outer_test_subjects=outer_test,
    )


def load_timelines(
    h5_path: Path,
    subjects: tuple[str, ...],
) -> tuple[dict[str, SubjectTimeline], float]:
    started = perf_counter()
    timelines: dict[str, SubjectTimeline] = {}
    with h5py.File(h5_path, "r") as handle:
        wave = handle["W1"]
        for subject in subjects:
            group = wave[subject]
            acceleration = np.asarray(group["X_raw"], dtype=np.float32)
            behaviour = np.asarray(group["y_behavior"], dtype=np.int64)
            transient = np.asarray(group["y_transient"], dtype=np.int64)
            valid = np.asarray(group["valid_mask"], dtype=bool)
            if acceleration.ndim != 2 or acceleration.shape[1] != 3:
                raise ValueError(f"Unexpected acceleration shape for {subject}")
            if not (
                acceleration.shape[0]
                == behaviour.size
                == transient.size
                == valid.size
            ):
                raise ValueError(f"Timeline length mismatch for {subject}")
            if not np.isfinite(acceleration).all():
                raise ValueError(f"Nonfinite acceleration found for {subject}")
            valid &= (behaviour >= 0) & (behaviour < 5)
            timelines[subject] = SubjectTimeline(
                subject_id=subject,
                acceleration=acceleration,
                behaviour=behaviour,
                transient=transient,
                valid=valid,
            )
    return timelines, perf_counter() - started


def _balanced_weights(counts: np.ndarray) -> np.ndarray:
    if np.any(counts <= 0):
        raise ValueError(f"Every training class must be present; counts={counts.tolist()}")
    weights = counts.sum() / (counts.size * counts.astype(np.float64))
    weights = np.clip(weights, 0.25, 4.0)
    weights /= weights.mean()
    return weights.astype(np.float32)


def training_statistics(
    training: dict[str, SubjectTimeline],
    validation_sample_count: int,
    h5_load_seconds: float,
    num_classes: int | None = None,
) -> PreparationSummary:
    started = perf_counter()
    axis_sum = np.zeros(3, dtype=np.float64)
    axis_square_sum = np.zeros(3, dtype=np.float64)
    sample_count = 0
    if num_classes is None:
        num_classes = 1 + max(
            int(timeline.behaviour[timeline.valid].max())
            for timeline in training.values()
            if timeline.valid.any()
        )
    behaviour_counts = np.zeros(int(num_classes), dtype=np.int64)
    transient_counts = np.zeros(2, dtype=np.int64)
    for timeline in training.values():
        values = timeline.acceleration.astype(np.float64, copy=False)
        axis_sum += values.sum(axis=0)
        axis_square_sum += np.square(values).sum(axis=0)
        sample_count += values.shape[0]
        valid_behaviour = timeline.behaviour[timeline.valid]
        behaviour_counts += np.bincount(
            valid_behaviour, minlength=int(num_classes)
        )[: int(num_classes)]
        valid_transient = timeline.transient[timeline.valid]
        if np.any((valid_transient < 0) | (valid_transient > 1)):
            raise ValueError("Transient targets must be binary wherever behaviour is valid")
        transient_counts += np.bincount(valid_transient, minlength=2)[:2]
    mean = axis_sum / sample_count
    variance = axis_square_sum / sample_count - np.square(mean)
    standard_deviation = np.sqrt(np.maximum(variance, 1e-12))
    normalisation_seconds = perf_counter() - started
    return PreparationSummary(
        h5_load_seconds=float(h5_load_seconds),
        normalisation_seconds=float(normalisation_seconds),
        training_samples=int(sample_count),
        validation_samples=int(validation_sample_count),
        axis_mean=tuple(float(value) for value in mean),
        axis_std=tuple(float(value) for value in standard_deviation),
        behaviour_counts=tuple(int(value) for value in behaviour_counts),
        transient_counts=tuple(int(value) for value in transient_counts),
        behaviour_weights=tuple(float(value) for value in _balanced_weights(behaviour_counts)),
        transient_weights=tuple(float(value) for value in _balanced_weights(transient_counts)),
    )


class TimelineWindowDataset(Dataset):
    """Subject-preserving, 50%-overlap windows or dense chunks."""

    def __init__(
        self,
        timelines: dict[str, SubjectTimeline],
        context_seconds: float,
        sampling_hz: float,
        mean: tuple[float, float, float],
        standard_deviation: tuple[float, float, float],
        dense: bool,
        hop_samples: int | None = None,
        common_edge_half_samples: int | None = None,
        require_center_valid: bool = False,
    ) -> None:
        self.timelines = timelines
        self.context_seconds = float(context_seconds)
        self.sampling_hz = float(sampling_hz)
        self.length = int(round(context_seconds * sampling_hz))
        self.hop = self.length // 2 if hop_samples is None else int(hop_samples)
        if self.length < 16 or self.hop < 1:
            raise ValueError("Context is too short")
        if self.length % 2:
            raise ValueError("Benchmark contexts must contain an even number of samples")
        self.mean = np.asarray(mean, dtype=np.float32)
        self.standard_deviation = np.asarray(standard_deviation, dtype=np.float32)
        if np.any(self.standard_deviation <= 0):
            raise ValueError("Normalisation standard deviations must be positive")
        self.dense = bool(dense)
        self.index: list[tuple[str, int]] = []
        for subject, timeline in sorted(timelines.items()):
            if common_edge_half_samples is None:
                starts = range(
                    0, timeline.behaviour.size - self.length + 1, self.hop
                )
            else:
                common_half = int(common_edge_half_samples)
                if common_half < self.length // 2:
                    raise ValueError("Common edge support cannot be shorter than context")
                centers = range(
                    common_half,
                    timeline.behaviour.size - common_half,
                    self.hop,
                )
                starts = (centre - self.length // 2 for centre in centers)
            for start in starts:
                if dense:
                    centre = start + self.length // 2
                    eligible = (
                        bool(timeline.valid[centre])
                        if require_center_valid
                        else bool(timeline.valid[start : start + self.length].any())
                    )
                    if eligible:
                        self.index.append((subject, start))
                else:
                    centre = start + self.length // 2
                    if timeline.valid[centre]:
                        self.index.append((subject, start))
        if not self.index:
            raise ValueError("No eligible windows were generated")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        subject, start = self.index[index]
        timeline = self.timelines[subject]
        stop = start + self.length
        values = timeline.acceleration[start:stop]
        values = ((values - self.mean) / self.standard_deviation).T.copy()
        x = torch.from_numpy(values)
        if not self.dense:
            centre = start + self.length // 2
            return (
                x,
                torch.tensor(int(timeline.behaviour[centre]), dtype=torch.long),
                torch.tensor(int(timeline.transient[centre]), dtype=torch.long),
            )
        behaviour = timeline.behaviour[start:stop].copy()
        transient = timeline.transient[start:stop].copy()
        valid = timeline.valid[start:stop]
        behaviour[~valid] = IGNORE_INDEX
        transient[~valid] = IGNORE_INDEX
        return (
            x,
            torch.from_numpy(behaviour),
            torch.from_numpy(transient),
        )


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
