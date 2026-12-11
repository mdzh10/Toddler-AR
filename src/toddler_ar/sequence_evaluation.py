"""Continuous-sequence metrics shared by window-to-one and dense HAR models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Segment:
    """A half-open activity segment on a common temporal grid."""

    block: int
    label: int
    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


def contiguous_blocks(
    timestamps: np.ndarray,
    step_seconds: float,
    tolerance_seconds: float = 1e-7,
) -> list[tuple[int, int]]:
    """Split sorted timestamps wherever the locked grid is interrupted."""

    values = np.asarray(timestamps, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("timestamps must be a nonempty one-dimensional array")
    if np.any(np.diff(values) <= 0):
        raise ValueError("timestamps must be strictly increasing within a subject")
    breaks = np.flatnonzero(
        np.abs(np.diff(values) - float(step_seconds)) > float(tolerance_seconds)
    )
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks + 1, [len(values)]))
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def run_length_segments(
    labels: np.ndarray,
    blocks: Iterable[tuple[int, int]],
) -> list[Segment]:
    """Collapse labels to segments without joining across annotation gaps."""

    values = np.asarray(labels, dtype=np.int64)
    output: list[Segment] = []
    for block_id, (block_start, block_stop) in enumerate(blocks):
        if block_start < 0 or block_stop > len(values) or block_start >= block_stop:
            raise ValueError("invalid contiguous block bounds")
        start = int(block_start)
        label = int(values[start])
        for index in range(start + 1, int(block_stop) + 1):
            if index == block_stop or int(values[index]) != label:
                output.append(Segment(block_id, label, start, index))
                if index < block_stop:
                    start = index
                    label = int(values[index])
    return output


def temporal_iou(first: Segment, second: Segment) -> float:
    """Temporal intersection-over-union for same-block segments."""

    if first.block != second.block:
        return 0.0
    intersection = max(0, min(first.stop, second.stop) - max(first.start, second.start))
    union = max(first.stop, second.stop) - min(first.start, second.start)
    return float(intersection / union) if union else 0.0


def segment_f1_counts(
    truth: list[Segment],
    prediction: list[Segment],
    threshold: float,
) -> tuple[int, int, int, float]:
    """Standard one-to-one segmental F1 used by temporal segmentation work."""

    used: set[int] = set()
    true_positive = 0
    false_positive = 0
    for predicted in prediction:
        best_iou = -1.0
        best_index = -1
        for index, actual in enumerate(truth):
            if index in used or predicted.label != actual.label:
                continue
            overlap = temporal_iou(predicted, actual)
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        if best_index >= 0 and best_iou >= float(threshold):
            true_positive += 1
            used.add(best_index)
        else:
            false_positive += 1
    false_negative = len(truth) - len(used)
    denominator = 2 * true_positive + false_positive + false_negative
    score = 2 * true_positive / denominator if denominator else 0.0
    return true_positive, false_positive, false_negative, float(score)


def levenshtein_distance(first: list[int], second: list[int]) -> int:
    """Memory-efficient Levenshtein distance for collapsed label sequences."""

    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for row_index, first_value in enumerate(first, start=1):
        current = [row_index]
        for column_index, second_value in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (first_value != second_value),
                )
            )
        previous = current
    return int(previous[-1])


def normalized_edit_score(
    truth: list[Segment],
    prediction: list[Segment],
) -> float:
    """Length-weighted normalized segmental edit score on a 0--100 scale."""

    blocks = sorted({segment.block for segment in truth} | {segment.block for segment in prediction})
    total_distance = 0
    total_denominator = 0
    for block in blocks:
        true_labels = [segment.label for segment in truth if segment.block == block]
        predicted_labels = [
            segment.label for segment in prediction if segment.block == block
        ]
        total_distance += levenshtein_distance(true_labels, predicted_labels)
        total_denominator += max(len(true_labels), len(predicted_labels))
    if not total_denominator:
        return 100.0
    return float(100.0 * (1.0 - total_distance / total_denominator))


def match_bouts(
    truth: list[Segment],
    prediction: list[Segment],
    minimum_iou: float,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Maximize total same-class IoU with one-to-one Hungarian assignment."""

    matches: list[tuple[int, int, float]] = []
    matched_truth: set[int] = set()
    matched_prediction: set[int] = set()
    groups = sorted({(segment.block, segment.label) for segment in truth + prediction})
    for block, label in groups:
        true_indices = [
            index
            for index, segment in enumerate(truth)
            if segment.block == block and segment.label == label
        ]
        predicted_indices = [
            index
            for index, segment in enumerate(prediction)
            if segment.block == block and segment.label == label
        ]
        if not true_indices or not predicted_indices:
            continue
        overlap = np.zeros((len(true_indices), len(predicted_indices)), dtype=np.float64)
        for row, true_index in enumerate(true_indices):
            for column, predicted_index in enumerate(predicted_indices):
                overlap[row, column] = temporal_iou(
                    truth[true_index], prediction[predicted_index]
                )
        rows, columns = linear_sum_assignment(1.0 - overlap)
        for row, column in zip(rows, columns):
            score = float(overlap[row, column])
            if score + 1e-12 < float(minimum_iou):
                continue
            true_index = true_indices[int(row)]
            predicted_index = predicted_indices[int(column)]
            matches.append((true_index, predicted_index, score))
            matched_truth.add(true_index)
            matched_prediction.add(predicted_index)
    return matches, matched_truth, matched_prediction


def boundary_events(
    segments: list[Segment],
    kind: str,
    step_seconds: float,
) -> list[tuple[int, int, float]]:
    """Return internal class-specific onset or offset events, excluding block edges."""

    if kind not in {"onset", "offset"}:
        raise ValueError("kind must be onset or offset")
    events: list[tuple[int, int, float]] = []
    for block in sorted({segment.block for segment in segments}):
        local = [segment for segment in segments if segment.block == block]
        selected = local[1:] if kind == "onset" else local[:-1]
        for segment in selected:
            grid_index = segment.start if kind == "onset" else segment.stop
            events.append((block, segment.label, float(grid_index * step_seconds)))
    return events


def boundary_f1_counts(
    truth: list[tuple[int, int, float]],
    prediction: list[tuple[int, int, float]],
    tolerance_seconds: float,
) -> tuple[int, int, int, float]:
    """One-to-one, same-class boundary F1 within a fixed temporal tolerance."""

    true_positive = 0
    groups = sorted({event[:2] for event in truth + prediction})
    for block, label in groups:
        actual = np.asarray(
            [time for event_block, value, time in truth if event_block == block and value == label]
        )
        predicted = np.asarray(
            [
                time
                for event_block, value, time in prediction
                if event_block == block and value == label
            ]
        )
        if not len(actual) or not len(predicted):
            continue
        distance = np.abs(actual[:, None] - predicted[None, :])
        rows, columns = linear_sum_assignment(distance)
        true_positive += int(
            np.sum(distance[rows, columns] <= float(tolerance_seconds) + 1e-12)
        )
    false_positive = len(prediction) - true_positive
    false_negative = len(truth) - true_positive
    denominator = 2 * true_positive + false_positive + false_negative
    score = 2 * true_positive / denominator if denominator else 1.0
    return true_positive, false_positive, false_negative, float(score)


def concordance_correlation_coefficient(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> float:
    """Lin's concordance correlation coefficient using population moments."""

    actual = np.asarray(truth, dtype=np.float64)
    estimated = np.asarray(prediction, dtype=np.float64)
    if actual.shape != estimated.shape or actual.ndim != 1 or not len(actual):
        raise ValueError("truth and prediction must be nonempty equal-length vectors")
    covariance = np.mean((actual - actual.mean()) * (estimated - estimated.mean()))
    denominator = actual.var() + estimated.var() + (actual.mean() - estimated.mean()) ** 2
    return float(2 * covariance / denominator) if denominator else 1.0
