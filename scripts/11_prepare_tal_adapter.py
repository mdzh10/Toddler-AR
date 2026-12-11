"""Prepare and audit toddler data for the pinned Bock et al. TAL repository."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.tal_adapter import (  # noqa: E402
    CLASS_NAMES,
    LABEL_DICT,
    annotation_database_entry,
    build_tal_blocks,
    reconstruct_annotation_labels,
    write_sensor_csv,
)


DEFAULT_OUTPUT = PROJECT_ROOT / "11_tal_repository_adapter_audit"
DEFAULT_TIMELINE = PROJECT_ROOT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
DEFAULT_UPSTREAM = DEFAULT_OUTPUT / "third_party" / "tal_for_har"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upstream_commit(upstream: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(upstream.resolve()), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout.strip()
    # Sandboxed Windows execution can reject a repository owned by the desktop
    # user as "dubious ownership". Resolve the immutable local ref without
    # changing the user's global git safety configuration.
    git_dir = upstream / ".git"
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    ref_name = head.removeprefix("ref: ")
    loose_ref = git_dir / Path(ref_name)
    if loose_ref.exists():
        return loose_ref.read_text(encoding="utf-8").strip()
    for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and line.endswith(f" {ref_name}"):
            return line.split(" ", 1)[0]
    raise RuntimeError(f"Cannot resolve upstream commit: {result.stderr.strip()}")


def load_subject(timeline_path: Path, subject_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(timeline_path, "r") as handle:
        group = handle["W1"][subject_id]
        acceleration = np.asarray(group["X_raw"], dtype=np.float32)
        labels = np.asarray(group["y_behavior"], dtype=np.int64)
        valid = np.asarray(group["valid_mask"], dtype=bool)
    return acceleration, labels, valid


def transition_rich_slice(labels: np.ndarray, width: int = 3000) -> tuple[int, int]:
    if len(labels) <= width:
        return 0, len(labels)
    changes = np.zeros(len(labels), dtype=np.int64)
    changes[1:] = labels[1:] != labels[:-1]
    score = np.convolve(changes, np.ones(width, dtype=np.int64), mode="valid")
    start = int(np.argmax(score))
    return start, start + width


def save_visual_validation(path: Path, subject_id: str, block) -> None:
    start, end = transition_rich_slice(block.labels)
    time_seconds = np.arange(start, end, dtype=np.float64) / 50.0
    centers = (block.window_starts + 25) / 50.0
    in_view = (centers >= time_seconds[0]) & (centers <= time_seconds[-1])

    figure, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True, layout="constrained")
    for axis_index, name in enumerate(("X", "Y", "Z")):
        axes[0].plot(
            time_seconds,
            block.acceleration[start:end, axis_index],
            linewidth=0.7,
            label=name,
        )
    axes[0].set_ylabel("Acceleration")
    axes[0].legend(ncol=3, loc="upper right")
    axes[0].set_title(f"Toddler {subject_id}: raw XYZ and TAL representation centers")
    for center in centers[in_view]:
        axes[0].axvline(center, color="black", alpha=0.04, linewidth=0.5)

    axes[1].step(time_seconds, block.labels[start:end], where="post", linewidth=1.2)
    axes[1].set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axes[1].set_xlabel("Seconds within contiguous valid block")
    axes[1].set_ylabel("Ground truth")
    axes[1].grid(axis="x", alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def adapted_model_config(
    model_name: str,
    upstream: Path,
    annotation_path: Path,
    feature_folder: Path,
    sensor_folder: Path,
) -> dict:
    if model_name not in {"actionformer", "temporalmaxer", "tridet"}:
        raise ValueError(f"Unsupported TAL model: {model_name}")
    source = upstream / "configs" / "baseline" / model_name / "wear_loso.yaml"
    with source.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update(
        {
            "dataset_name": "toddler",
            # TAL necessarily has an implicit background/abstention state. There
            # are no background annotations in valid toddler blocks.
            "has_null": True,
            "anno_json": [str(annotation_path.resolve())],
            "two_stage": False,
        }
    )
    config["dataset"].update(
        {
            "feat_folder": str(feature_folder.resolve()),
            "sens_folder": str(sensor_folder.resolve()),
            "sampling_rate": 50,
            "feat_stride": 25,
            "num_frames": 50,
            "input_dim": 150,
            "num_classes": 5,
            "max_seq_len": 2816,
            "tiou_thresholds": [0.3, 0.4, 0.5, 0.6, 0.7],
        }
    )
    config["opt"].update(
        {
            "learning_rate": 1.0e-4,
            "epochs": 300,
            "warmup": True,
            "warmup_epochs": 5,
            "schedule_type": "plateau_after_warmup",
            "scheduler_patience": 10,
            "scheduler_factor": 0.5,
            "minimum_learning_rate": 1.0e-7,
            "early_stopping_patience": 35,
        }
    )
    config["loader"].update({"train_batch_size": 2, "test_batch_size": 1, "num_workers": 4})
    config["audit"] = {
        "architecture_source": "mariusbock/tal_for_har",
        "architecture_source_commit": upstream_commit(upstream),
        "inner_validation_fold": 0,
        "outer_folds": 5,
        "prediction_grid_seconds": 0.5,
        "annotation_gaps_split_sequences": True,
        "ground_truth_has_null": False,
        "implicit_detection_background": True,
        "training_authorized": False,
    }
    return config


def run(subject_id: str, timeline_path: Path, output: Path, upstream: Path) -> None:
    feature_folder = output / "adapter_data" / "raw_features_50hz_1s_50pct"
    sensor_folder = output / "adapter_data" / "raw_sensor_blocks"
    annotation_folder = output / "adapter_data" / "annotations"
    validation_folder = output / "validation"
    config_folder = output / "configs"
    for folder in (feature_folder, sensor_folder, annotation_folder, validation_folder, config_folder):
        folder.mkdir(parents=True, exist_ok=True)

    acceleration, labels, valid = load_subject(timeline_path, subject_id)
    blocks, summary = build_tal_blocks(subject_id, acceleration, labels, valid)
    if not blocks:
        raise RuntimeError(f"Subject {subject_id} has no TAL-eligible block")

    database: dict[str, dict[str, object]] = {}
    manifest_rows: list[dict[str, object]] = []
    for block in blocks:
        np.save(feature_folder / f"{block.key}.npy", block.features)
        write_sensor_csv(sensor_folder / f"{block.key}.csv", block)
        database[block.key] = annotation_database_entry(block, "Validation")
        reconstructed = reconstruct_annotation_labels(block.annotations, len(block.labels))
        exact = bool(np.array_equal(reconstructed, block.labels))
        if not exact:
            raise AssertionError(f"Annotation round-trip failed for {block.key}")
        manifest_rows.append(
            {
                "key": block.key,
                "subject_id": block.subject_id,
                "source_start": block.source_start,
                "source_end_exclusive": block.source_end_exclusive,
                "samples": len(block.labels),
                "duration_seconds": block.duration_seconds,
                "feature_steps": len(block.features),
                "feature_dim": block.features.shape[1],
                "bouts": len(block.annotations),
                "annotation_roundtrip_exact": exact,
            }
        )

    annotation = {
        "version": "toddler-tal-adapter-audit-v1",
        "taxonomy": [],
        "database": database,
        "label_dict": LABEL_DICT,
    }
    annotation_path = annotation_folder / f"audit_subject_{subject_id}.json"
    annotation_path.write_text(json.dumps(annotation, indent=2), encoding="utf-8")

    manifest_path = validation_folder / f"subject_{subject_id}_block_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    save_visual_validation(
        validation_folder / f"subject_{subject_id}_timeline_validation.png",
        subject_id,
        max(blocks, key=lambda item: len(item.labels)),
    )

    config_paths: dict[str, str] = {}
    for model_name in ("temporalmaxer", "tridet", "actionformer"):
        config = adapted_model_config(
            model_name, upstream, annotation_path, feature_folder, sensor_folder
        )
        config_path = config_folder / f"{model_name}_toddler_raw_audit.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        config_paths[model_name] = str(config_path.resolve())

    metadata = {
        "experiment": "11_tal_repository_adapter_audit",
        "status": "ADAPTER_GENERATED_NOT_TRAINED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audit_subject": subject_id,
        "timeline_path": str(timeline_path.resolve()),
        "timeline_sha256": sha256_file(timeline_path),
        "upstream_repository": "https://github.com/mariusbock/tal_for_har",
        "upstream_commit": upstream_commit(upstream),
        "upstream_license": "CC BY-NC-SA 4.0",
        "sampling_hz": 50,
        "window_samples": 50,
        "stride_samples": 25,
        "input_dim": 150,
        "label_dict": LABEL_DICT,
        "summary": summary,
        "annotation_json": str(annotation_path.resolve()),
        "configs": config_paths,
        "training_performed": False,
    }
    (output / "adapter_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subject", required=True, help="study ID of the participant used for the adapter audit outputs"
    )
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.subject, arguments.timeline, arguments.output, arguments.upstream)
