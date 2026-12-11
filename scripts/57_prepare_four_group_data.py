"""Prepare the locked one-fold NVM/SED/LPA/MVPA experiment data.

This creates a separate 50-Hz timeline and fold-0 annotation files without
modifying the canonical five-class artifacts.  Fine labels are remapped at
sample level so that postural transitions and the uncommon activities follow
the final four-group definition exactly.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "57_four_group_onefold"
SOURCE_H5 = ROOT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
TARGET_H5 = OUTPUT / "data" / "toddler_continuous_50hz_four_group.h5"
SOURCE_ANNOTATIONS = (
    ROOT / "25_harnet5_final_outer_refit_cache" / "feature_cache_v2_global_grid" / "fold_0"
)
TARGET_ANNOTATIONS = OUTPUT / "annotations" / "fold_0"
SOURCE_TAL_ANNOTATIONS = ROOT / "11_tal_repository_adapter_audit" / "full_cache" / "annotations"
TARGET_TAL_ANNOTATIONS = OUTPUT / "tal_annotations"

CLASS_NAMES = ("NVM", "SED", "LPA", "MVPA")

# y_orig values are the frozen fine-label IDs in configs/labels.yaml.
FINE_TO_GROUP = {
    0: 0,   # carried by adult
    1: 3,   # climb down
    2: 3,   # climb up
    3: 3,   # crawl
    4: -1,  # falling: point event, excluded
    5: 1,   # held by adult
    6: 3,   # jumping
    7: 2,   # kneeling
    8: 1,   # lie down
    9: 0,   # picked up
    10: 1,  # pushed on toy
    11: 3,  # ride a ride-on toy
    12: 3,  # roll around
    13: 3,  # run
    14: 0,  # set down
    15: 2,  # sit down
    16: 1,  # sitting
    17: 3,  # slide down a surface
    18: 3,  # slide down slide
    19: 2,  # squatting
    20: 2,  # stand up
    21: 2,  # standing
    22: 3,  # supported walking
    23: 3,  # walk
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def remap_fine(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    result = np.full(values.shape, -1, dtype=np.int8)
    for fine_id, group_id in FINE_TO_GROUP.items():
        result[values == fine_id] = group_id
    unknown = np.unique(values[(values >= 0) & ~np.isin(values, list(FINE_TO_GROUP))])
    if unknown.size:
        raise ValueError(f"Unknown fine labels: {unknown.tolist()}")
    return result


def copy_timeline() -> dict[str, Any]:
    TARGET_H5.parent.mkdir(parents=True, exist_ok=True)
    if TARGET_H5.exists():
        TARGET_H5.unlink()
    counts = np.zeros(4, dtype=np.int64)
    valid_samples = 0
    subjects = 0
    with h5py.File(SOURCE_H5, "r") as source, h5py.File(TARGET_H5, "w") as target:
        source_wave = source["W1"]
        target_wave = target.create_group("W1")
        for subject in sorted(source_wave, key=int):
            subjects += 1
            old = source_wave[subject]
            new = target_wave.create_group(subject)
            for key, value in old.attrs.items():
                new.attrs[key] = value
            fine = np.asarray(old["y_orig"], dtype=np.int16)
            behaviour = remap_fine(fine)
            valid = np.asarray(old["valid_mask"], dtype=bool) & (behaviour >= 0)
            for name in ("X_raw", "source_index", "y_orig", "y_transient"):
                new.create_dataset(name, data=np.asarray(old[name]), chunks=True)
            new.create_dataset("y_behavior", data=behaviour, chunks=True)
            new.create_dataset("valid_mask", data=valid, chunks=True)
            counts += np.bincount(behaviour[valid], minlength=4)[:4]
            valid_samples += int(valid.sum())
    return {
        "subjects": subjects,
        "valid_samples": valid_samples,
        "class_counts_50hz": counts.tolist(),
        "class_seconds": (counts / 50.0).tolist(),
    }


def segments(labels: np.ndarray, valid: np.ndarray) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    start = 0
    while start < len(labels):
        if not valid[start] or labels[start] < 0:
            start += 1
            continue
        label = int(labels[start])
        stop = start + 1
        while stop < len(labels) and valid[stop] and int(labels[stop]) == label:
            stop += 1
        result.append((start, stop, label))
        start = stop
    return result


def rebuild_annotation(source_path: Path, target_path: Path) -> dict[str, Any]:
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    database = payload["database"]
    total_segments = 0
    with h5py.File(TARGET_H5, "r") as handle:
        for block_id, record in database.items():
            subject = str(record["subject_id"])
            start = int(record["source_start_sample"])
            stop = int(record["source_end_sample_exclusive"])
            group = handle["W1"][subject]
            labels = np.asarray(group["y_behavior"][start:stop], dtype=np.int8)
            valid = np.asarray(group["valid_mask"][start:stop], dtype=bool)
            runs = segments(labels, valid)
            annotations = []
            for left, right, label in runs:
                length = (right - left) / 50.0
                annotations.append(
                    {
                        "all-segments": None,
                        "agreement": None,
                        "label": CLASS_NAMES[label],
                        "length": length,
                        "coverage": length / float(record["duration"]),
                        "context-distance": None,
                        "segment": [left / 50.0, right / 50.0],
                        "segment (frames)": [float(left), float(right)],
                        "label_id": label,
                        "context-size": None,
                        "num-instances": len(runs),
                    }
                )
            record["annotations"] = annotations
            total_segments += len(annotations)
    payload["version"] = "paper1-four-group-onefold-v1"
    payload["taxonomy"] = list(CLASS_NAMES)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"blocks": len(database), "segments": total_segments}


def build_reference_grid() -> dict[str, Any]:
    split = pd.read_csv(ROOT / "03_subject_splits" / "outer_folds.csv", dtype={"subject_id": str})
    test_subjects = set(split.loc[split["outer_fold"] == 0, "subject_id"])
    annotation = json.loads(
        (TARGET_ANNOTATIONS / "outer_test_annotation.json").read_text(encoding="utf-8")
    )["database"]
    rows: list[dict[str, Any]] = []
    with h5py.File(TARGET_H5, "r") as handle:
        for block_id, record in annotation.items():
            subject = str(record["subject_id"])
            if subject not in test_subjects:
                raise AssertionError("Fold-0 test annotation contains a development subject")
            start = int(record["source_start_sample"])
            stop = int(record["source_end_sample_exclusive"])
            first = ((start + 125 + 24) // 25) * 25
            last = stop - 125
            if first > last:
                continue
            centers = np.arange(first, last + 1, 25, dtype=np.int64)
            group = handle["W1"][subject]
            truth = np.asarray(group["y_behavior"])[centers]
            valid = np.asarray(group["valid_mask"])[centers]
            for center, label, ok in zip(centers, truth, valid, strict=True):
                if ok and 0 <= int(label) < 4:
                    rows.append(
                        {
                            "subject_id": subject,
                            "block_id": block_id,
                            "center_sample_50hz": int(center),
                            "timestamp_seconds": float(center / 50.0),
                            "outer_fold": 0,
                            "y_true": int(label),
                        }
                    )
    frame = pd.DataFrame(rows).sort_values(["subject_id", "block_id", "center_sample_50hz"])
    if frame.duplicated(["subject_id", "block_id", "center_sample_50hz"]).any():
        raise AssertionError("Duplicate reference-grid key")
    frame.to_csv(OUTPUT / "data" / "fold0_reference_grid.csv", index=False)
    return {"rows": len(frame), "subjects": int(frame["subject_id"].nunique())}


def main() -> None:
    # --timeline-only (added for the public release): write only the four-group HDF5
    # timeline used by the leave-one-subject-out experiments 60-69. The default run also
    # rebuilds fold-0 annotations from development Experiment 25, which is not released.
    timeline_only = "--timeline-only" in sys.argv[1:]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "class_names": CLASS_NAMES,
        "fine_to_group": FINE_TO_GROUP,
        "timeline": copy_timeline(),
    }
    if not timeline_only:
        for stage in ("outer_development", "outer_test"):
            summary[f"{stage}_annotation"] = rebuild_annotation(
                SOURCE_ANNOTATIONS / f"{stage}_annotation.json",
                TARGET_ANNOTATIONS / f"{stage}_annotation.json",
            )
        summary["tal_development_annotation"] = rebuild_annotation(
            SOURCE_TAL_ANNOTATIONS / "outer_fold_0.json",
            TARGET_TAL_ANNOTATIONS / "outer_fold_0.json",
        )
        summary["tal_test_annotation"] = rebuild_annotation(
            SOURCE_TAL_ANNOTATIONS / "outer_fold_0_sealed_test.json",
            TARGET_TAL_ANNOTATIONS / "outer_fold_0_sealed_test.json",
        )
        summary["reference_grid"] = build_reference_grid()
    summary["source_h5_sha256"] = sha256_file(SOURCE_H5)
    summary["target_h5_sha256"] = sha256_file(TARGET_H5)
    summary["status"] = "PASS"
    (OUTPUT / "data" / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
