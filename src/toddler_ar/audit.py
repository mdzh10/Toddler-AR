"""Read-only scientific audit of the supplied HDF5 and demographics file."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .labels import LabelSpec


REQUIRED_DATASETS = ("X_raw", "y", "y_orig")


@dataclass(frozen=True)
class AuditPaths:
    h5_path: Path
    demographics_path: Path
    output_dir: Path
    wave: str = "W1"


def _bout_count(labels: np.ndarray, target: int) -> int:
    mask = labels == target
    if not np.any(mask):
        return 0
    return int(mask[0]) + int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def _unknown_bouts(labels: np.ndarray, unknown_label: int = -1) -> int:
    return _bout_count(labels, unknown_label)


def _load_demographics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "Participant ID",
        "Wave",
        "Sex (1=male)",
        "Height (cm)",
        "Weight (kg)",
        "Age at Anthropometry (months)",
        "Age at Visit (months)",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Demographics file is missing columns: {sorted(missing)}")
    frame = frame.loc[frame["Wave"] == 1].copy()
    frame["subject_id"] = frame["Participant ID"].astype(int).astype(str)
    if frame["subject_id"].duplicated().any():
        duplicated = frame.loc[frame["subject_id"].duplicated(), "subject_id"].tolist()
        raise ValueError(f"Duplicate W1 demographics rows: {duplicated}")
    return frame.set_index("subject_id", drop=False)


def run_audit(
    paths: AuditPaths,
    labels: LabelSpec,
    unknown_label: int = -1,
) -> dict[str, pd.DataFrame]:
    """Audit all subjects without modifying or excluding source data."""

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    demographics = _load_demographics(paths.demographics_path)

    manifest_rows: list[dict] = []
    subject_rows: list[dict] = []
    fine_rows: list[dict] = []
    quality_rows: list[dict] = []
    excluded_rows: list[dict] = []

    with h5py.File(paths.h5_path, "r") as h5:
        if paths.wave not in h5:
            raise KeyError(f"Wave {paths.wave!r} not found; available={list(h5.keys())}")
        root = h5[paths.wave]
        global_fs = float(h5.attrs.get("fs", np.nan))
        original_map = json.loads(h5.attrs.get("original_behavior_to_id", "{}"))
        id_to_h5_name = {int(value): key for key, value in original_map.items()}

        for subject_id in sorted(root.keys(), key=int):
            group = root[subject_id]
            issues: list[tuple[str, str, str]] = []
            missing_datasets = [name for name in REQUIRED_DATASETS if name not in group]
            if missing_datasets:
                issues.append(("error", "missing_dataset", ",".join(missing_datasets)))
                for severity, code, detail in issues:
                    quality_rows.append(
                        {
                            "subject_id": subject_id,
                            "severity": severity,
                            "issue_code": code,
                            "detail": detail,
                        }
                    )
                excluded_rows.append(
                    {
                        "subject_id": subject_id,
                        "status": "candidate_exclusion",
                        "reason": "missing required HDF5 dataset",
                    }
                )
                continue

            accel = np.asarray(group["X_raw"], dtype=np.float64)
            prior_y = np.asarray(group["y"]).reshape(-1)
            fine_y = np.asarray(group["y_orig"]).reshape(-1).astype(np.int64)
            lengths = {len(accel), len(prior_y), len(fine_y)}
            if len(lengths) != 1:
                issues.append(("error", "length_mismatch", str(sorted(lengths))))

            fs = float(group.attrs.get("fs", global_fs))
            n_samples = int(len(fine_y))
            duration_seconds = n_samples / fs if np.isfinite(fs) and fs > 0 else np.nan
            finite_mask = np.isfinite(accel)
            nonfinite_values = int(np.size(accel) - np.count_nonzero(finite_mask))
            if nonfinite_values:
                issues.append(("error", "nonfinite_acceleration", str(nonfinite_values)))
            if accel.ndim != 2 or accel.shape[1] != 3:
                issues.append(("error", "invalid_acceleration_shape", str(accel.shape)))
            if not np.isclose(fs, 100.0, rtol=0.0, atol=0.01):
                issues.append(("review", "unexpected_sampling_rate", f"{fs:.6g}"))

            observed_ids = set(int(value) for value in np.unique(fine_y))
            permitted_ids = set(labels.fine_labels) | {unknown_label}
            unexpected_ids = sorted(observed_ids - permitted_ids)
            if unexpected_ids:
                issues.append(("error", "unknown_fine_label_id", str(unexpected_ids)))

            labeled_mask = fine_y != unknown_label
            retained_mask = np.isin(fine_y, sorted(labels.retained_fine_ids))
            excluded_mask = labeled_mask & ~retained_mask
            annotation_coverage = float(np.mean(labeled_mask)) if n_samples else np.nan
            retained_coverage = float(np.mean(retained_mask)) if n_samples else np.nan
            if annotation_coverage < 1.0:
                issues.append(
                    (
                        "info",
                        "unlabeled_intervals_present",
                        f"samples={int(np.count_nonzero(~labeled_mask))}; "
                        f"coverage={annotation_coverage:.6f}",
                    )
                )
            if np.any(excluded_mask):
                excluded_counts = Counter(int(v) for v in fine_y[excluded_mask])
                issues.append(("review", "excluded_fine_labels_present", str(dict(excluded_counts))))

            demographics_present = subject_id in demographics.index
            if not demographics_present:
                issues.append(("review", "missing_demographics", "No W1 row"))
                demo = None
            else:
                demo = demographics.loc[subject_id]

            accel_min = float(np.nanmin(accel)) if accel.size else np.nan
            accel_max = float(np.nanmax(accel)) if accel.size else np.nan
            max_abs_accel = float(np.nanmax(np.abs(accel))) if accel.size else np.nan

            manifest_rows.append(
                {
                    "subject_id": subject_id,
                    "wave": paths.wave,
                    "h5_file": str(paths.h5_path.resolve()),
                    "h5_group": f"/{paths.wave}/{subject_id}",
                    "sampling_hz": fs,
                    "n_samples": n_samples,
                    "duration_seconds": duration_seconds,
                    "duration_minutes": duration_seconds / 60.0,
                    "annotation_coverage": annotation_coverage,
                    "retained_label_coverage": retained_coverage,
                    "n_unlabeled_samples": int(np.count_nonzero(~labeled_mask)),
                    "n_excluded_label_samples": int(np.count_nonzero(excluded_mask)),
                    "n_unknown_bouts": _unknown_bouts(fine_y, unknown_label),
                    "demographics_present": demographics_present,
                    "accel_min_g": accel_min,
                    "accel_max_g": accel_max,
                    "max_abs_accel_g": max_abs_accel,
                    "nonfinite_accel_values": nonfinite_values,
                    "qc_status": "needs_review" if any(x[0] in {"error", "review"} for x in issues) else "pass",
                }
            )

            subject_row = {
                "subject_id": subject_id,
                "duration_minutes": duration_seconds / 60.0,
                "annotation_coverage": annotation_coverage,
                "retained_label_coverage": retained_coverage,
                "n_labeled_bouts": int(np.count_nonzero(np.r_[True, fine_y[1:] != fine_y[:-1]] & labeled_mask)),
            }
            if demo is not None:
                subject_row.update(
                    {
                        "sex_code_1_male": demo["Sex (1=male)"],
                        "height_cm": demo["Height (cm)"],
                        "weight_kg": demo["Weight (kg)"],
                        "age_anthropometry_months": demo["Age at Anthropometry (months)"],
                        "age_visit_months": demo["Age at Visit (months)"],
                    }
                )
            subject_rows.append(subject_row)

            for fine_id, item in labels.fine_labels.items():
                count = int(np.count_nonzero(fine_y == fine_id))
                fine_rows.append(
                    {
                        "subject_id": subject_id,
                        "fine_id": fine_id,
                        "fine_name": item.name,
                        "h5_fine_name": id_to_h5_name.get(fine_id, ""),
                        "class_id": item.class_id,
                        "class_name": "" if item.class_id is None else labels.class_names[item.class_id],
                        "transient": item.transient,
                        "excluded": item.excluded,
                        "n_samples": count,
                        "duration_seconds": count / fs,
                        "n_bouts": _bout_count(fine_y, fine_id),
                    }
                )

            for severity, code, detail in issues:
                quality_rows.append(
                    {
                        "subject_id": subject_id,
                        "severity": severity,
                        "issue_code": code,
                        "detail": detail,
                    }
                )

    h5_subjects = {row["subject_id"] for row in manifest_rows}
    for subject_id in sorted(set(demographics.index) - h5_subjects, key=int):
        quality_rows.append(
            {
                "subject_id": subject_id,
                "severity": "info",
                "issue_code": "demographics_without_h5_session",
                "detail": "W1 demographics row exists but subject is absent from HDF5",
            }
        )

    frames = {
        "dataset_manifest": pd.DataFrame(manifest_rows),
        "subject_summary": pd.DataFrame(subject_rows),
        "fine_activity_summary": pd.DataFrame(fine_rows),
        "annotation_quality_report": pd.DataFrame(
            quality_rows,
            columns=["subject_id", "severity", "issue_code", "detail"],
        ),
        "excluded_sessions": pd.DataFrame(
            excluded_rows,
            columns=["subject_id", "status", "reason"],
        ),
    }

    for name, frame in frames.items():
        frame.to_csv(paths.output_dir / f"{name}.csv", index=False)

    summary = {
        "h5_path": str(paths.h5_path.resolve()),
        "demographics_path": str(paths.demographics_path.resolve()),
        "wave": paths.wave,
        "n_h5_subjects": len(frames["dataset_manifest"]),
        "total_duration_hours": float(frames["dataset_manifest"]["duration_seconds"].sum() / 3600.0),
        "mean_annotation_coverage": float(frames["dataset_manifest"]["annotation_coverage"].mean()),
        "total_unlabeled_samples": int(frames["dataset_manifest"]["n_unlabeled_samples"].sum()),
        "candidate_exclusions": len(frames["excluded_sessions"]),
        "quality_issue_counts": frames["annotation_quality_report"]["issue_code"].value_counts().to_dict(),
        "label_spec": {
            "class_names": dict(labels.class_names),
            "fine_labels": {key: asdict(value) for key, value in labels.fine_labels.items()},
        },
    }
    (paths.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return frames
