"""Experiment 3: create balanced nested subject-wise cross-validation folds."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.splits import (  # noqa: E402
    PartitionProblem,
    balanced_capacities,
    constraints_pass,
    search_worker,
)


SEED = 20260812
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
RANDOM_CANDIDATES_PER_WORKER = 2_000
SWAP_STEPS_PER_WORKER = 10_000

CLASS_NAMES = [
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assignment_fingerprint(frame: pd.DataFrame) -> str:
    canonical = frame.sort_values("subject_id", key=lambda x: x.astype(int)).to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_subject_table() -> pd.DataFrame:
    temporal = pd.read_csv(PROJECT_ROOT / "02b_bout_statistics" / "subject_temporal_summary.csv")
    manifest = pd.read_csv(PROJECT_ROOT / "02_timeline_50hz" / "resampling_manifest.csv")
    demographics = pd.read_csv(PROJECT_ROOT / "Growth-Data.csv")
    demographics = demographics.loc[demographics["Wave"] == 1].copy()
    demographics["subject_id"] = demographics["Participant ID"].astype(int)

    temporal["subject_id"] = temporal["subject_id"].astype(int)
    manifest["subject_id"] = manifest["subject_id"].astype(int)
    table = temporal.merge(
        manifest[["subject_id", "unlabeled_or_excluded_samples"]], on="subject_id", how="left"
    ).merge(
        demographics[
            [
                "subject_id",
                "Sex (1=male)",
                "Height (cm)",
                "Weight (kg)",
                "Age at Visit (months)",
            ]
        ],
        on="subject_id",
        how="left",
        validate="one_to_one",
    )
    table = table.sort_values("subject_id").reset_index(drop=True)
    table["male_count"] = (table["Sex (1=male)"] == 1).astype(float)
    table["female_count"] = (table["Sex (1=male)"] == 2).astype(float)
    table["sex_missing_count"] = table["Sex (1=male)"].isna().astype(float)
    table["unlabeled_minutes"] = table["unlabeled_or_excluded_samples"] / 50.0 / 60.0
    for column in ["Height (cm)", "Weight (kg)", "Age at Visit (months)"]:
        if table[column].isna().any():
            table[f"{column}_missing"] = table[column].isna().astype(float)
            table[column] = table[column].fillna(table[column].median())
        else:
            table[f"{column}_missing"] = 0.0
    return table


def make_problem(table: pd.DataFrame, n_folds: int) -> tuple[PartitionProblem, list[str]]:
    class_columns = [f"minutes_{name}" for name in CLASS_NAMES]
    balance_columns = class_columns + [
        "valid_minutes",
        "transient_minutes",
        "unlabeled_minutes",
        "male_count",
        "female_count",
        "sex_missing_count",
        "Age at Visit (months)",
        "Height (cm)",
        "Weight (kg)",
        "Age at Visit (months)_missing",
        "Height (cm)_missing",
        "Weight (kg)_missing",
    ]
    weights = np.array(
        [5.0] * 5
        + [1.5, 2.5, 1.0, 1.0, 1.0, 0.5, 0.75, 0.5, 0.5, 0.25, 0.25, 0.25],
        dtype=float,
    )
    class_durations = table[class_columns].to_numpy(dtype=float)
    problem = PartitionProblem(
        balance_features=table[balance_columns].to_numpy(dtype=float),
        feature_weights=weights,
        class_durations=class_durations,
        class_presence=class_durations > 0,
        capacities=balanced_capacities(len(table), n_folds),
    )
    problem.validate()
    return problem, balance_columns


def parallel_search(
    problem: PartitionProblem,
    base_seed: int,
    workers: int,
) -> tuple[np.ndarray, float, dict]:
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                search_worker,
                problem,
                base_seed + worker * 10_007,
                RANDOM_CANDIDATES_PER_WORKER,
                SWAP_STEPS_PER_WORKER,
            ): worker
            for worker in range(workers)
        }
        for future in as_completed(futures):
            worker = futures[future]
            assignment, score, valid_candidates = future.result()
            results.append((assignment, score, worker, valid_candidates))
            print(
                f"search worker {worker:02d}: score={score:.8f}; "
                f"valid_random_candidates={valid_candidates}",
                flush=True,
            )
    results.sort(key=lambda item: (item[1], item[2]))
    assignment, score, worker, _ = results[0]
    diagnostics = {
        "winning_worker": worker,
        "winning_score": score,
        "total_valid_random_candidates": int(sum(item[3] for item in results)),
        "worker_scores": {str(item[2]): item[1] for item in results},
    }
    return assignment, score, diagnostics


def constraint_rows(
    table: pd.DataFrame,
    assignment: np.ndarray,
    scope: str,
    outer_test_fold: int | None,
) -> list[dict]:
    rows = []
    class_columns = [f"minutes_{name}" for name in CLASS_NAMES]
    for fold in sorted(np.unique(assignment)):
        for role, mask in [
            ("held_out", assignment == fold),
            ("complement", assignment != fold),
        ]:
            subset = table.loc[mask]
            present = {name: bool((subset[column] > 0).any()) for name, column in zip(CLASS_NAMES, class_columns)}
            rows.append(
                {
                    "scope": scope,
                    "outer_test_fold": outer_test_fold,
                    "fold": int(fold),
                    "partition_role": role,
                    "n_subjects": len(subset),
                    "all_classes_present": all(present.values()),
                    **{f"present_{name}": value for name, value in present.items()},
                }
            )
    return rows


def balance_rows(
    table: pd.DataFrame,
    assignment: np.ndarray,
    scope: str,
    outer_test_fold: int | None,
) -> list[dict]:
    rows = []
    global_class_minutes = np.array([table[f"minutes_{name}"].sum() for name in CLASS_NAMES])
    global_class_proportion = global_class_minutes / global_class_minutes.sum()
    for fold in sorted(np.unique(assignment)):
        subset = table.loc[assignment == fold]
        class_minutes = np.array([subset[f"minutes_{name}"].sum() for name in CLASS_NAMES])
        class_proportion = class_minutes / class_minutes.sum()
        row = {
            "scope": scope,
            "outer_test_fold": outer_test_fold,
            "fold": int(fold),
            "n_subjects": len(subset),
            "valid_minutes": subset["valid_minutes"].sum(),
            "transient_minutes": subset["transient_minutes"].sum(),
            "annotation_coverage_mean": subset["annotation_coverage"].mean(),
            "male_n": int(subset["male_count"].sum()),
            "female_n": int(subset["female_count"].sum()),
            "age_visit_mean": subset["Age at Visit (months)"].mean(),
            "height_cm_mean": subset["Height (cm)"].mean(),
            "weight_kg_mean": subset["Weight (kg)"].mean(),
        }
        for index, name in enumerate(CLASS_NAMES):
            row[f"minutes_{name}"] = class_minutes[index]
            row[f"proportion_{name}"] = class_proportion[index]
            row[f"proportion_deviation_{name}"] = class_proportion[index] - global_class_proportion[index]
        rows.append(row)
    return rows


def main() -> None:
    output_dir = PROJECT_ROOT / "03_subject_splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_subject_table()
    workers = os.cpu_count() or 1

    outer_problem, balance_columns = make_problem(table, N_OUTER_FOLDS)
    outer_assignment, outer_score, outer_diagnostics = parallel_search(
        outer_problem, SEED, workers
    )
    if not constraints_pass(outer_assignment, outer_problem.class_presence):
        raise RuntimeError("Selected outer assignment violates class-presence constraints")
    outer_folds = table[["subject_id"]].copy()
    outer_folds["outer_fold"] = outer_assignment
    outer_folds.to_csv(output_dir / "outer_folds.csv", index=False)

    all_assignments = outer_folds.copy()
    inner_rows = []
    constraint_report = constraint_rows(table, outer_assignment, "outer", None)
    balance_report = balance_rows(table, outer_assignment, "outer", None)
    inner_diagnostics = {}

    for outer_fold in range(N_OUTER_FOLDS):
        train_mask = outer_assignment != outer_fold
        outer_train = table.loc[train_mask].reset_index(drop=True)
        inner_problem, _ = make_problem(outer_train, N_INNER_FOLDS)
        inner_assignment, inner_score, diagnostics = parallel_search(
            inner_problem,
            SEED + (outer_fold + 1) * 1_000_003,
            workers,
        )
        if not constraints_pass(inner_assignment, inner_problem.class_presence):
            raise RuntimeError(f"Inner assignment for outer fold {outer_fold} violates constraints")
        inner_frame = outer_train[["subject_id"]].copy()
        inner_frame.insert(0, "outer_test_fold", outer_fold)
        inner_frame["inner_fold"] = inner_assignment
        inner_rows.append(inner_frame)
        mapping = dict(zip(inner_frame["subject_id"], inner_frame["inner_fold"]))
        all_assignments[f"inner_fold_when_outer_{outer_fold}_test"] = all_assignments[
            "subject_id"
        ].map(mapping).fillna(-1).astype(int)
        constraint_report.extend(
            constraint_rows(outer_train, inner_assignment, "inner", outer_fold)
        )
        balance_report.extend(balance_rows(outer_train, inner_assignment, "inner", outer_fold))
        inner_diagnostics[str(outer_fold)] = {
            "score": inner_score,
            **diagnostics,
        }

    inner_folds = pd.concat(inner_rows, ignore_index=True)
    inner_folds.to_csv(output_dir / "inner_folds.csv", index=False)
    all_assignments.to_csv(output_dir / "all_assignments.csv", index=False)
    constraints = pd.DataFrame(constraint_report)
    balance = pd.DataFrame(balance_report)
    constraints.to_csv(output_dir / "split_constraint_report.csv", index=False)
    balance.to_csv(output_dir / "split_balance_report.csv", index=False)
    table.to_csv(output_dir / "subject_balance_inputs.csv", index=False)

    if not constraints["all_classes_present"].all():
        raise RuntimeError("A saved train/validation/test constraint check failed")
    if set(outer_folds["subject_id"]) != set(table["subject_id"]):
        raise RuntimeError("Outer folds do not cover every subject exactly once")
    for outer_fold in range(N_OUTER_FOLDS):
        expected = set(table.loc[outer_assignment != outer_fold, "subject_id"])
        observed = set(inner_folds.loc[inner_folds["outer_test_fold"] == outer_fold, "subject_id"])
        if expected != observed:
            raise RuntimeError(f"Inner folds for outer {outer_fold} do not cover outer-training subjects")

    search_config = {
        "seed": SEED,
        "n_outer_folds": N_OUTER_FOLDS,
        "n_inner_folds": N_INNER_FOLDS,
        "workers": workers,
        "random_candidates_per_worker": RANDOM_CANDIDATES_PER_WORKER,
        "swap_steps_per_worker": SWAP_STEPS_PER_WORKER,
        "balance_features": balance_columns,
        "feature_weights": outer_problem.feature_weights.tolist(),
        "class_proportion_loss_weight": 3.0,
        "outer_capacities": list(outer_problem.capacities),
        "hard_constraints": [
            "subject_disjoint",
            "all_five_classes_in_each_held_out_fold",
            "all_five_classes_in_each_complement",
        ],
    }
    (output_dir / "split_search_config.json").write_text(
        json.dumps(search_config, indent=2), encoding="utf-8"
    )
    metadata = {
        "experiment": "03_balanced_nested_subject_folds",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_subjects": len(table),
        "workers": workers,
        "outer_score": outer_score,
        "outer_diagnostics": outer_diagnostics,
        "inner_diagnostics": inner_diagnostics,
        "outer_folds_sha256": sha256_file(output_dir / "outer_folds.csv"),
        "inner_folds_sha256": sha256_file(output_dir / "inner_folds.csv"),
        "assignment_fingerprint": assignment_fingerprint(all_assignments),
        "all_constraints_pass": bool(constraints["all_classes_present"].all()),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "configs" / "labels.yaml", output_dir / "labels_snapshot.yaml")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
