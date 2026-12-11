"""Build lossless all-subject TAL features and frozen five-fold annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toddler_ar.deep_data import load_frozen_timing_split  # noqa: E402
from toddler_ar.tal_adapter import (  # noqa: E402
    LABEL_DICT,
    annotation_database_entry,
    build_tal_blocks,
    reconstruct_annotation_labels,
)


OUTPUT = PROJECT_ROOT / "11_tal_repository_adapter_audit" / "full_cache"
TIMELINE = PROJECT_ROOT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
OUTER_CSV = PROJECT_ROOT / "03_subject_splits" / "outer_folds.csv"
INNER_CSV = PROJECT_ROOT / "03_subject_splits" / "inner_folds.csv"
AUDIT_CONFIG = (
    PROJECT_ROOT
    / "11_tal_repository_adapter_audit"
    / "configs"
    / "temporalmaxer_toddler_raw_audit.yaml"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    started = perf_counter()
    feature_folder = OUTPUT / "raw_features_50hz_1s_50pct"
    annotation_folder = OUTPUT / "annotations"
    sensor_folder = OUTPUT / "sensor_blocks_not_materialized"
    config_folder = OUTPUT / "configs"
    for folder in (feature_folder, annotation_folder, sensor_folder, config_folder):
        folder.mkdir(parents=True, exist_ok=True)

    blocks_by_subject: dict[str, list] = {}
    manifest: list[dict[str, object]] = []
    with h5py.File(TIMELINE, "r") as handle:
        wave = handle["W1"]
        for subject_id in sorted(wave, key=int):
            group = wave[subject_id]
            blocks, summary = build_tal_blocks(
                subject_id,
                np.asarray(group["X_raw"], dtype=np.float32),
                np.asarray(group["y_behavior"], dtype=np.int64),
                np.asarray(group["valid_mask"], dtype=bool),
            )
            if summary["skipped_short_block_samples"] != 0:
                raise AssertionError(f"Short valid block loss for subject {subject_id}")
            blocks_by_subject[subject_id] = blocks
            for block in blocks:
                reconstructed = reconstruct_annotation_labels(block.annotations, len(block.labels))
                if not np.array_equal(reconstructed, block.labels):
                    raise AssertionError(f"Annotation round-trip failed for {block.key}")
                feature_path = feature_folder / f"{block.key}.npy"
                np.save(feature_path, block.features)
                manifest.append(
                    {
                        "key": block.key,
                        "subject_id": subject_id,
                        "source_start": block.source_start,
                        "source_end_exclusive": block.source_end_exclusive,
                        "samples": len(block.labels),
                        "feature_steps": len(block.features),
                        "feature_dim": block.features.shape[1],
                        "bouts": len(block.annotations),
                        "feature_sha256": sha256_file(feature_path),
                    }
                )

    manifest_path = OUTPUT / "feature_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    fold_summaries: list[dict[str, object]] = []
    with AUDIT_CONFIG.open(encoding="utf-8") as handle:
        base_config = yaml.safe_load(handle)
    for outer_fold in range(5):
        split = load_frozen_timing_split(
            OUTER_CSV,
            INNER_CSV,
            outer_test_fold=outer_fold,
            inner_validation_fold=0,
        )
        roles = {
            **{subject: "Training" for subject in split.train_subjects},
            **{subject: "Validation" for subject in split.validation_subjects},
            **{subject: "Testing" for subject in split.outer_test_subjects},
        }
        database: dict[str, dict[str, object]] = {}
        block_counts = {"Training": 0, "Validation": 0, "Testing": 0}
        for subject_id, blocks in blocks_by_subject.items():
            subset = roles[subject_id]
            for block in blocks:
                database[block.key] = annotation_database_entry(block, subset)
                block_counts[subset] += 1
        development_database = {
            key: value for key, value in database.items() if value["subset"] != "Testing"
        }
        test_database = {
            key: value for key, value in database.items() if value["subset"] == "Testing"
        }
        annotation = {
            "version": "toddler-tal-fivefold-development-v2",
            "taxonomy": [],
            "database": development_database,
            "label_dict": LABEL_DICT,
            "split_metadata": {
                "outer_fold": outer_fold,
                "inner_validation_fold": 0,
                "train_subjects": list(split.train_subjects),
                "validation_subjects": list(split.validation_subjects),
                "test_subjects": list(split.outer_test_subjects),
                "protocol": "frozen_fivefold_not_loso",
                "outer_test_annotations_in_file": False,
            },
        }
        annotation_path = annotation_folder / f"outer_fold_{outer_fold}.json"
        annotation_path.write_text(json.dumps(annotation, indent=2), encoding="utf-8")
        test_annotation = {
            "version": "toddler-tal-fivefold-sealed-test-v2",
            "taxonomy": [],
            "database": test_database,
            "label_dict": LABEL_DICT,
            "split_metadata": {
                "outer_fold": outer_fold,
                "test_subjects": list(split.outer_test_subjects),
                "protocol": "frozen_fivefold_sealed_test_not_loso",
            },
        }
        test_annotation_path = annotation_folder / f"outer_fold_{outer_fold}_sealed_test.json"
        test_annotation_path.write_text(json.dumps(test_annotation, indent=2), encoding="utf-8")

        config = json.loads(json.dumps(base_config))
        config["anno_json"] = [str(annotation_path.resolve())]
        config["dataset"]["feat_folder"] = str(feature_folder.resolve())
        config["dataset"]["sens_folder"] = str(sensor_folder.resolve())
        config["train_split"] = ["training"]
        config["val_split"] = ["validation"]
        config["test_split"] = ["testing"]
        config["audit"].update(
            {
                "outer_fold": outer_fold,
                "protocol": "frozen_fivefold_not_loso",
                "training_authorized": outer_fold == 0,
                "outer_test_access_authorized": False,
            }
        )
        config_path = config_folder / f"temporalmaxer_toddler_raw_outer_fold_{outer_fold}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        fold_summaries.append(
            {
                "outer_fold": outer_fold,
                "train_subjects": len(split.train_subjects),
                "validation_subjects": len(split.validation_subjects),
                "test_subjects": len(split.outer_test_subjects),
                "train_blocks": block_counts["Training"],
                "validation_blocks": block_counts["Validation"],
                "test_blocks": block_counts["Testing"],
                "annotation_sha256": sha256_file(annotation_path),
                "sealed_test_annotation_sha256": sha256_file(test_annotation_path),
            }
        )

    metadata = {
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "frozen_fivefold_not_loso",
        "subjects": len(blocks_by_subject),
        "blocks": len(manifest),
        "features": sum(int(row["feature_steps"]) for row in manifest),
        "bouts": sum(int(row["bouts"]) for row in manifest),
        "timeline_sha256": sha256_file(TIMELINE),
        "outer_folds_sha256": sha256_file(OUTER_CSV),
        "inner_folds_sha256": sha256_file(INNER_CSV),
        "elapsed_seconds": perf_counter() - started,
        "folds": fold_summaries,
        "training_performed": False,
    }
    (OUTPUT / "cache_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
