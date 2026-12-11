"""Experiment 1: build and validate the common continuous 50 Hz timeline."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.labels import load_label_spec  # noqa: E402
from toddler_ar.timeline import build_lookup_arrays, resample_continuous_timeline  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resample_subject(task: dict) -> dict:
    """Worker entry point; each process opens the source HDF5 read-only."""

    with h5py.File(task["h5_path"], "r") as h5:
        group = h5[task["wave"]][task["subject_id"]]
        accel = np.asarray(group["X_raw"], dtype=np.float64)
        fine_labels = np.asarray(group["y_orig"], dtype=np.int64)
        source_hz = float(group.attrs.get("fs", task["source_hz"]))

    timeline = resample_continuous_timeline(
        accel=accel,
        fine_labels=fine_labels,
        source_hz=source_hz,
        target_hz=task["target_hz"],
        behavior_lookup=np.asarray(task["behavior_lookup"], dtype=np.int8),
        transient_lookup=np.asarray(task["transient_lookup"], dtype=np.int8),
        unknown_label=task["unknown_label"],
    )
    return {
        "subject_id": task["subject_id"],
        "source_hz": source_hz,
        "source_n": len(accel),
        "source_fine_counts": dict(Counter(int(x) for x in fine_labels)),
        "accel": timeline.accel,
        "fine_labels": timeline.fine_labels,
        "behavior_labels": timeline.behavior_labels,
        "transient_labels": timeline.transient_labels,
        "valid_mask": timeline.valid_mask,
        "source_indices": timeline.source_indices,
    }


def main() -> None:
    config_path = PROJECT_ROOT / "configs" / "data.yaml"
    labels_path = PROJECT_ROOT / "configs" / "labels.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = load_label_spec(labels_path)
    source_path = PROJECT_ROOT / config["h5_path"]
    output_dir = PROJECT_ROOT / "02_timeline_50hz"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "toddler_continuous_50hz.h5"
    temporary_path = output_dir / "toddler_continuous_50hz.h5.incomplete"

    source_hz = float(config["source_sampling_hz"])
    target_hz = float(config["target_sampling_hz"])
    unknown_label = int(config["unknown_label"])
    fine_to_class = {key: value.class_id for key, value in labels.fine_labels.items()}
    behavior_lookup, transient_lookup = build_lookup_arrays(
        fine_to_class,
        labels.transient_fine_ids,
        unknown_label=unknown_label,
    )

    with h5py.File(source_path, "r") as source_h5:
        wave = config["h5_wave"]
        subject_ids = sorted(source_h5[wave].keys(), key=int)

    workers = os.cpu_count() or 1
    task_template = {
        "h5_path": str(source_path),
        "wave": config["h5_wave"],
        "source_hz": source_hz,
        "target_hz": target_hz,
        "unknown_label": unknown_label,
        "behavior_lookup": behavior_lookup.tolist(),
        "transient_lookup": transient_lookup.tolist(),
    }
    tasks = [{**task_template, "subject_id": sid} for sid in subject_ids]

    if temporary_path.exists():
        temporary_path.unlink()

    manifest_rows: list[dict] = []
    class_rows: list[dict] = []
    quality_rows: list[dict] = []
    completed: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_subject = {executor.submit(resample_subject, task): task["subject_id"] for task in tasks}
        for future in as_completed(future_to_subject):
            subject_id = future_to_subject[future]
            completed[subject_id] = future.result()
            print(f"resampled subject {subject_id}", flush=True)

    with h5py.File(temporary_path, "w") as output_h5:
        output_h5.attrs.update(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_file": str(source_path.resolve()),
                "source_sha256": sha256_file(source_path),
                "source_sampling_hz": source_hz,
                "target_sampling_hz": target_hz,
                "resampling_method": "scipy.signal.resample_poly",
                "resampling_window": "kaiser_beta_5.0",
                "resampling_padtype": "line",
                "categorical_alignment": "source label at exact target-grid timestamp",
                "unknown_label": unknown_label,
                "class_names_json": json.dumps(dict(labels.class_names)),
                "fine_to_class_json": json.dumps(fine_to_class),
                "transient_fine_ids_json": json.dumps(sorted(labels.transient_fine_ids)),
            }
        )
        wave_group = output_h5.create_group(config["h5_wave"])
        for subject_id in subject_ids:
            result = completed[subject_id]
            group = wave_group.create_group(subject_id)
            group.create_dataset(
                "X_raw",
                data=result["accel"],
                compression="gzip",
                compression_opts=4,
                shuffle=True,
                chunks=True,
            )
            group.create_dataset(
                "y_orig", data=result["fine_labels"], compression="gzip", compression_opts=4
            )
            group.create_dataset(
                "y_behavior", data=result["behavior_labels"], compression="gzip", compression_opts=4
            )
            group.create_dataset(
                "y_transient", data=result["transient_labels"], compression="gzip", compression_opts=4
            )
            group.create_dataset(
                "valid_mask",
                data=result["valid_mask"].astype(np.uint8),
                compression="gzip",
                compression_opts=4,
            )
            group.create_dataset(
                "source_index",
                data=result["source_indices"],
                compression="gzip",
                compression_opts=4,
            )
            target_n = len(result["fine_labels"])
            group.attrs.update(
                {
                    "source_sampling_hz": result["source_hz"],
                    "target_sampling_hz": target_hz,
                    "source_n_samples": result["source_n"],
                    "target_n_samples": target_n,
                    "source_duration_seconds": result["source_n"] / result["source_hz"],
                    "target_duration_seconds": target_n / target_hz,
                    "time_origin_seconds": 0.0,
                }
            )

            valid = result["valid_mask"]
            behavior = result["behavior_labels"]
            transient = result["transient_labels"]
            fine = result["fine_labels"]
            duration_difference = target_n / target_hz - result["source_n"] / result["source_hz"]
            expected_target_n = int(np.ceil(result["source_n"] * target_hz / result["source_hz"]))
            issues = []
            if target_n != expected_target_n:
                issues.append(("error", "unexpected_target_length", f"{target_n}!={expected_target_n}"))
            if abs(duration_difference) > 1.0 / target_hz + 1e-9:
                issues.append(("error", "duration_mismatch", f"{duration_difference:.9f}"))
            if not np.isfinite(result["accel"]).all():
                issues.append(("error", "nonfinite_resampled_acceleration", "present"))
            if not np.array_equal(valid, behavior != unknown_label):
                issues.append(("error", "valid_mask_mismatch", "behavior labels disagree"))
            if np.any((transient[valid] != 0) & (transient[valid] != 1)):
                issues.append(("error", "invalid_transient_value", "valid samples must be 0/1"))
            for severity, code, detail in issues:
                quality_rows.append(
                    {"subject_id": subject_id, "severity": severity, "issue_code": code, "detail": detail}
                )

            manifest_rows.append(
                {
                    "subject_id": subject_id,
                    "source_n_samples": result["source_n"],
                    "target_n_samples": target_n,
                    "source_duration_seconds": result["source_n"] / result["source_hz"],
                    "target_duration_seconds": target_n / target_hz,
                    "duration_difference_seconds": duration_difference,
                    "valid_samples": int(np.count_nonzero(valid)),
                    "unlabeled_or_excluded_samples": int(np.count_nonzero(~valid)),
                    "annotation_coverage": float(np.mean(valid)),
                    "transient_samples": int(np.count_nonzero(transient == 1)),
                    "transient_fraction_of_valid": float(np.mean(transient[valid] == 1)),
                    "accel_min_g": float(np.min(result["accel"])),
                    "accel_max_g": float(np.max(result["accel"])),
                    "qc_status": "needs_review" if issues else "pass",
                }
            )
            for class_id, class_name in labels.class_names.items():
                count = int(np.count_nonzero(behavior == class_id))
                class_rows.append(
                    {
                        "subject_id": subject_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "n_samples": count,
                        "duration_seconds": count / target_hz,
                        "fraction_of_valid": count / max(int(np.count_nonzero(valid)), 1),
                    }
                )
            for fine_id, item in labels.fine_labels.items():
                if np.count_nonzero(fine == fine_id) and item.excluded:
                    quality_rows.append(
                        {
                            "subject_id": subject_id,
                            "severity": "review",
                            "issue_code": "excluded_fine_label_present",
                            "detail": f"fine_id={fine_id}; name={item.name}",
                        }
                    )

    shutil.move(str(temporary_path), str(output_path))
    manifest = pd.DataFrame(manifest_rows).sort_values("subject_id", key=lambda s: s.astype(int))
    class_distribution = pd.DataFrame(class_rows).sort_values(
        ["subject_id", "class_id"], key=lambda s: s.astype(int) if s.name == "subject_id" else s
    )
    quality = pd.DataFrame(
        quality_rows, columns=["subject_id", "severity", "issue_code", "detail"]
    )
    manifest.to_csv(output_dir / "resampling_manifest.csv", index=False)
    class_distribution.to_csv(output_dir / "class_distribution_50hz.csv", index=False)
    quality.to_csv(output_dir / "timeline_quality_report.csv", index=False)

    metadata = {
        "experiment": "01_timeline_50hz",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256_file(source_path),
        "labels_sha256": sha256_file(labels_path),
        "config_sha256": sha256_file(config_path),
        "n_subjects": len(subject_ids),
        "workers": workers,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "h5py": h5py.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "output_file": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "total_source_samples": int(manifest["source_n_samples"].sum()),
        "total_target_samples": int(manifest["target_n_samples"].sum()),
        "mean_annotation_coverage": float(manifest["annotation_coverage"].mean()),
        "n_qc_issues": len(quality),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copy2(config_path, output_dir / "data_config_snapshot.yaml")
    shutil.copy2(labels_path, output_dir / "labels_snapshot.yaml")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
