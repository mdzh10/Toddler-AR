"""Constrained, duration-aware subject-fold optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PartitionProblem:
    balance_features: np.ndarray
    feature_weights: np.ndarray
    class_durations: np.ndarray
    class_presence: np.ndarray
    capacities: tuple[int, ...]

    def validate(self) -> None:
        n_subjects = self.balance_features.shape[0]
        if self.class_durations.shape[0] != n_subjects:
            raise ValueError("Class-duration and feature row counts differ")
        if self.class_presence.shape != self.class_durations.shape:
            raise ValueError("Class presence must match class durations")
        if self.balance_features.shape[1] != len(self.feature_weights):
            raise ValueError("Feature weights do not match balance features")
        if sum(self.capacities) != n_subjects:
            raise ValueError("Fold capacities do not sum to subject count")
        if min(self.capacities) <= 0:
            raise ValueError("Every fold capacity must be positive")


def balanced_capacities(n_subjects: int, n_folds: int) -> tuple[int, ...]:
    """Return deterministic fold sizes differing by no more than one."""

    base, remainder = divmod(n_subjects, n_folds)
    return tuple(base + (fold < remainder) for fold in range(n_folds))


def assignment_from_permutation(permutation: np.ndarray, capacities: tuple[int, ...]) -> np.ndarray:
    assignment = np.empty(len(permutation), dtype=np.int16)
    offset = 0
    for fold, capacity in enumerate(capacities):
        assignment[permutation[offset : offset + capacity]] = fold
        offset += capacity
    return assignment


def constraints_pass(assignment: np.ndarray, class_presence: np.ndarray) -> bool:
    """Require every fold and its complement to contain every class."""

    assignment = np.asarray(assignment)
    presence = np.asarray(class_presence, dtype=bool)
    for fold in np.unique(assignment):
        fold_mask = assignment == fold
        if not np.all(np.any(presence[fold_mask], axis=0)):
            return False
        if not np.all(np.any(presence[~fold_mask], axis=0)):
            return False
    return True


def partition_score(assignment: np.ndarray, problem: PartitionProblem) -> float:
    """Score fold distribution similarity; lower is better."""

    problem.validate()
    assignment = np.asarray(assignment)
    n_folds = len(problem.capacities)
    if len(assignment) != problem.balance_features.shape[0]:
        raise ValueError("Assignment length differs from subject count")
    counts = np.bincount(assignment, minlength=n_folds)
    if tuple(int(x) for x in counts) != problem.capacities:
        return float("inf")
    if not constraints_pass(assignment, problem.class_presence):
        return float("inf")

    indicator = np.eye(n_folds, dtype=np.float64)[assignment]
    fold_sums = indicator.T @ problem.balance_features
    global_sums = problem.balance_features.sum(axis=0)
    target_shares = np.asarray(problem.capacities, dtype=float) / len(assignment)
    safe_global = np.where(global_sums > 0, global_sums, 1.0)
    observed_shares = fold_sums / safe_global
    share_error = observed_shares - target_shares[:, None]
    feature_loss = np.mean((share_error**2) * problem.feature_weights[None, :])

    fold_class = indicator.T @ problem.class_durations
    fold_valid = np.maximum(fold_class.sum(axis=1, keepdims=True), 1e-12)
    observed_class_proportions = fold_class / fold_valid
    global_class_proportions = problem.class_durations.sum(axis=0)
    global_class_proportions = global_class_proportions / global_class_proportions.sum()
    class_proportion_loss = np.mean(
        ((observed_class_proportions - global_class_proportions[None, :]) ** 2)
        / np.maximum(global_class_proportions[None, :], 1e-6)
    )
    return float(feature_loss + 3.0 * class_proportion_loss)


def improve_by_swaps(
    assignment: np.ndarray,
    problem: PartitionProblem,
    rng: np.random.Generator,
    n_steps: int,
) -> tuple[np.ndarray, float]:
    """Greedily improve a valid fixed-capacity assignment using pair swaps."""

    best = np.asarray(assignment, dtype=np.int16).copy()
    best_score = partition_score(best, problem)
    n_subjects = len(best)
    for _ in range(n_steps):
        left, right = rng.integers(0, n_subjects, size=2)
        if left == right or best[left] == best[right]:
            continue
        candidate = best.copy()
        candidate[left], candidate[right] = candidate[right], candidate[left]
        score = partition_score(candidate, problem)
        if score < best_score:
            best = candidate
            best_score = score
    return best, best_score


def search_worker(
    problem: PartitionProblem,
    seed: int,
    n_random: int,
    n_swap_steps: int,
) -> tuple[np.ndarray, float, int]:
    """Independent deterministic random-restart search worker."""

    problem.validate()
    rng = np.random.default_rng(seed)
    n_subjects = problem.balance_features.shape[0]
    best_assignment: np.ndarray | None = None
    best_score = float("inf")
    valid_candidates = 0
    for _ in range(n_random):
        candidate = assignment_from_permutation(rng.permutation(n_subjects), problem.capacities)
        score = partition_score(candidate, problem)
        if np.isfinite(score):
            valid_candidates += 1
        if score < best_score:
            best_assignment = candidate
            best_score = score
    if best_assignment is None:
        raise RuntimeError("Worker did not find a constraint-satisfying assignment")
    improved, improved_score = improve_by_swaps(
        best_assignment, problem, rng=rng, n_steps=n_swap_steps
    )
    return improved, improved_score, valid_candidates
