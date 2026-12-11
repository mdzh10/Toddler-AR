"""Shared leakage-safe training and evaluation utilities for deep HAR models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


@dataclass
class EarlyStoppingState:
    """Track meaningful validation improvement without inspecting test data."""

    patience: int
    min_delta: float
    best_score: float = float("-inf")
    best_epoch: int = 0
    bad_epochs: int = 0

    def update(self, score: float, epoch: int, count_patience: bool) -> bool:
        improved = score > self.best_score + self.min_delta
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
        elif count_patience:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def participant_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
) -> float:
    scores: list[float] = []
    for subject in np.unique(subject_ids):
        mask = subject_ids == subject
        present = np.unique(y_true[mask])
        scores.append(
            float(
                f1_score(
                    y_true[mask],
                    y_pred[mask],
                    labels=present,
                    average="macro",
                    zero_division=0,
                )
            )
        )
    if not scores:
        raise ValueError("Participant Macro-F1 requires at least one subject")
    return float(np.mean(scores))


def participant_metric_rows(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    outer_folds: np.ndarray,
    class_names: tuple[str, ...],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for subject in np.unique(subject_ids):
        mask = subject_ids == subject
        truth = y_true[mask]
        prediction = y_pred[mask]
        present = np.unique(truth)
        row: dict[str, float | int | str] = {
            "subject_id": str(subject),
            "outer_fold": int(np.unique(outer_folds[mask]).item()),
            "n_predictions": int(mask.sum()),
            "behavior_macro_f1_present_classes": float(
                f1_score(
                    truth,
                    prediction,
                    labels=present,
                    average="macro",
                    zero_division=0,
                )
            ),
            "behavior_balanced_accuracy": float(
                balanced_accuracy_score(truth, prediction)
            ),
            "behavior_weighted_f1": float(
                f1_score(truth, prediction, average="weighted", zero_division=0)
            ),
        }
        for class_id, class_name in enumerate(class_names):
            support = int(np.sum(truth == class_id))
            row[f"support_{class_name}"] = support
            row[f"f1_{class_name}"] = (
                float(
                    f1_score(
                        truth == class_id,
                        prediction == class_id,
                        zero_division=0,
                    )
                )
                if support
                else float("nan")
            )
        rows.append(row)
    return rows


def balanced_class_weights(
    labels: np.ndarray,
    classes: int,
    minimum: float = 0.25,
    maximum: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels.astype(np.int64), minlength=classes)[:classes]
    if np.any(counts == 0):
        raise ValueError(f"Every training class must be present: {counts.tolist()}")
    weights = labels.size / (classes * counts.astype(np.float64))
    weights = np.clip(weights, minimum, maximum)
    weights /= weights.mean()
    return counts, weights.astype(np.float32)


def assign_purity_stratum(purity: np.ndarray) -> np.ndarray:
    """Apply the prespecified mutually exclusive local-consistency strata."""

    values = np.asarray(purity, dtype=float)
    result = np.full(values.shape, "<50%", dtype=object)
    result[(values >= 0.50) & (values < 0.75)] = "50-<75%"
    result[(values >= 0.75) & (values < 0.90)] = "75-<90%"
    result[(values >= 0.90) & (values < 1.0 - 1e-12)] = "90-<100%"
    result[values >= 1.0 - 1e-12] = "100%"
    return result
