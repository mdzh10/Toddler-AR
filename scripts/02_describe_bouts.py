"""Experiment 2: characterize fine/coarse bouts and behavioral transitions."""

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

from toddler_ar.bouts import (  # noqa: E402
    context_support_table,
    count_adjacent_transitions,
    extract_bouts,
    shannon_entropy,
    summarize_bout_durations,
)
from toddler_ar.labels import load_label_spec  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_subject(task: dict) -> dict:
    with h5py.File(task["timeline_path"], "r") as h5:
        group = h5[task["wave"]][task["subject_id"]]
        fine = np.asarray(group["y_orig"], dtype=np.int64)
        behavior = np.asarray(group["y_behavior"], dtype=np.int64)
        transient = np.asarray(group["y_transient"], dtype=np.int64)
        valid = np.asarray(group["valid_mask"], dtype=bool)
        fs = float(group.attrs["target_sampling_hz"])

    subject_id = task["subject_id"]
    fine_spec = task["fine_spec"]
    class_names = task["class_names"]
    fine_bouts = extract_bouts(fine, valid)
    coarse_bouts = extract_bouts(behavior, valid)

    fine_rows = []
    for label, start, end in zip(fine_bouts.label, fine_bouts.start, fine_bouts.end):
        spec = fine_spec[int(label)]
        fine_rows.append(
            {
                "subject_id": subject_id,
                "fine_id": int(label),
                "fine_name": spec["name"],
                "class_id": spec["class_id"],
                "class_name": class_names[int(spec["class_id"])],
                "transient": bool(spec["transient"]),
                "start_sample": int(start),
                "end_sample_exclusive": int(end),
                "start_seconds": float(start / fs),
                "end_seconds": float(end / fs),
                "duration_seconds": float((end - start) / fs),
            }
        )

    coarse_rows = []
    for label, start, end in zip(coarse_bouts.label, coarse_bouts.start, coarse_bouts.end):
        coarse_rows.append(
            {
                "subject_id": subject_id,
                "class_id": int(label),
                "class_name": class_names[int(label)],
                "start_sample": int(start),
                "end_sample_exclusive": int(end),
                "start_seconds": float(start / fs),
                "end_seconds": float(end / fs),
                "duration_seconds": float((end - start) / fs),
            }
        )

    valid_samples = int(np.count_nonzero(valid))
    valid_minutes = valid_samples / fs / 60.0
    session_minutes = len(valid) / fs / 60.0
    coarse_transitions = count_adjacent_transitions(behavior, valid)
    fine_transitions = count_adjacent_transitions(fine, valid)
    summary = {
        "subject_id": subject_id,
        "session_minutes": session_minutes,
        "valid_minutes": valid_minutes,
        "annotation_coverage": valid_samples / len(valid),
        "n_fine_bouts": len(fine_rows),
        "n_coarse_bouts": len(coarse_rows),
        "fine_transitions": fine_transitions,
        "coarse_transitions": coarse_transitions,
        "fine_transitions_per_valid_minute": fine_transitions / valid_minutes,
        "coarse_transitions_per_valid_minute": coarse_transitions / valid_minutes,
        "coarse_transitions_per_session_minute": coarse_transitions / session_minutes,
        "transient_samples": int(np.count_nonzero(transient == 1)),
        "transient_minutes": float(np.count_nonzero(transient == 1) / fs / 60.0),
        "transient_fraction_of_valid": float(np.mean(transient[valid] == 1)),
        "activity_entropy": shannon_entropy(behavior[valid]),
    }
    for class_id, class_name in class_names.items():
        summary[f"minutes_{class_name}"] = float(np.count_nonzero(behavior == int(class_id)) / fs / 60.0)

    quality = []
    fine_duration_samples = sum(row["end_sample_exclusive"] - row["start_sample"] for row in fine_rows)
    coarse_duration_samples = sum(row["end_sample_exclusive"] - row["start_sample"] for row in coarse_rows)
    if fine_duration_samples != valid_samples:
        quality.append(
            {
                "subject_id": subject_id,
                "severity": "error",
                "issue_code": "fine_bout_duration_mismatch",
                "detail": f"{fine_duration_samples}!={valid_samples}",
            }
        )
    if coarse_duration_samples != valid_samples:
        quality.append(
            {
                "subject_id": subject_id,
                "severity": "error",
                "issue_code": "coarse_bout_duration_mismatch",
                "detail": f"{coarse_duration_samples}!={valid_samples}",
            }
        )
    transient_from_bouts = sum(
        row["end_sample_exclusive"] - row["start_sample"] for row in fine_rows if row["transient"]
    )
    if transient_from_bouts != summary["transient_samples"]:
        quality.append(
            {
                "subject_id": subject_id,
                "severity": "error",
                "issue_code": "transient_duration_mismatch",
                "detail": f"{transient_from_bouts}!={summary['transient_samples']}",
            }
        )
    return {
        "fine_bouts": fine_rows,
        "coarse_bouts": coarse_rows,
        "subject_summary": summary,
        "quality": quality,
    }


def main() -> None:
    data_config_path = PROJECT_ROOT / "configs" / "data.yaml"
    labels_path = PROJECT_ROOT / "configs" / "labels.yaml"
    config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    labels = load_label_spec(labels_path)
    timeline_path = PROJECT_ROOT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
    output_dir = PROJECT_ROOT / "02b_bout_statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(timeline_path, "r") as h5:
        wave = config["h5_wave"]
        subject_ids = sorted(h5[wave].keys(), key=int)

    fine_spec = {
        fine_id: {
            "name": item.name,
            "class_id": item.class_id,
            "transient": item.transient,
        }
        for fine_id, item in labels.fine_labels.items()
        if not item.excluded and item.class_id is not None
    }
    class_names = dict(labels.class_names)
    workers = os.cpu_count() or 1
    tasks = [
        {
            "timeline_path": str(timeline_path),
            "wave": wave,
            "subject_id": subject_id,
            "fine_spec": fine_spec,
            "class_names": class_names,
        }
        for subject_id in subject_ids
    ]

    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(describe_subject, task): task["subject_id"] for task in tasks}
        for future in as_completed(futures):
            subject_id = futures[future]
            results[subject_id] = future.result()
            print(f"described subject {subject_id}", flush=True)

    fine_bouts = pd.DataFrame(
        [row for subject_id in subject_ids for row in results[subject_id]["fine_bouts"]]
    )
    coarse_bouts = pd.DataFrame(
        [row for subject_id in subject_ids for row in results[subject_id]["coarse_bouts"]]
    )
    subject_summary = pd.DataFrame([results[sid]["subject_summary"] for sid in subject_ids])
    quality = pd.DataFrame(
        [row for subject_id in subject_ids for row in results[subject_id]["quality"]],
        columns=["subject_id", "severity", "issue_code", "detail"],
    )

    fine_summary = summarize_bout_durations(
        fine_bouts, ["fine_id", "fine_name", "class_id", "class_name", "transient"]
    )
    coarse_summary = summarize_bout_durations(coarse_bouts, ["class_id", "class_name"])
    transient_summary = summarize_bout_durations(
        fine_bouts.loc[fine_bouts["transient"]],
        ["fine_id", "fine_name", "class_id", "class_name"],
    )
    contexts = [int(x) for x in config["context_seconds"]]
    overlap = float(config["window_overlap_fraction"])
    context_fine = context_support_table(
        fine_bouts,
        ["fine_id", "fine_name", "class_id", "class_name", "transient"],
        contexts,
        overlap,
    )
    context_fine.insert(0, "level", "fine")
    context_coarse = context_support_table(
        coarse_bouts, ["class_id", "class_name"], contexts, overlap
    )
    context_coarse.insert(0, "level", "coarse")
    context_support = pd.concat([context_fine, context_coarse], ignore_index=True, sort=False)

    preplanned_rare_ids = {6, 10, 12, 13}
    rare_activity = fine_summary.copy()
    rare_activity["rank_by_total_duration_ascending"] = rare_activity[
        "total_duration_seconds"
    ].rank(method="min", ascending=True).astype(int)
    rare_activity["preplanned_sensitivity_activity"] = rare_activity["fine_id"].isin(
        preplanned_rare_ids
    )
    rare_activity = rare_activity.sort_values("total_duration_seconds", ascending=True)

    outputs = {
        "fine_bouts": fine_bouts,
        "coarse_bouts": coarse_bouts,
        "fine_bout_summary": fine_summary,
        "coarse_bout_summary": coarse_summary,
        "transient_bout_summary": transient_summary,
        "subject_temporal_summary": subject_summary,
        "context_support_1_to_10s": context_support,
        "rare_activity_summary": rare_activity,
        "bout_quality_report": quality,
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)

    metadata = {
        "experiment": "02_bout_transition_characterization",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "timeline_sha256": sha256_file(timeline_path),
        "labels_sha256": sha256_file(labels_path),
        "config_sha256": sha256_file(data_config_path),
        "n_subjects": len(subject_ids),
        "workers": workers,
        "n_fine_bouts": len(fine_bouts),
        "n_coarse_bouts": len(coarse_bouts),
        "total_transitions": int(subject_summary["coarse_transitions"].sum()),
        "median_transitions_per_valid_minute": float(
            subject_summary["coarse_transitions_per_valid_minute"].median()
        ),
        "n_qc_issues": len(quality),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "h5py": h5py.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copy2(data_config_path, output_dir / "data_config_snapshot.yaml")
    shutil.copy2(labels_path, output_dir / "labels_snapshot.yaml")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
