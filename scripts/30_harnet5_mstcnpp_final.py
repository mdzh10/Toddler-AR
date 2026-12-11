"""Experiment 30: leakage-safe HARNet5 features followed by canonical MS-TCN++."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sklearn
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.deep_data import load_frozen_timing_split  # noqa: E402
from toddler_ar.deep_models import BehaviorMSTCNPP, trainable_parameters  # noqa: E402
from toddler_ar.deep_training import EarlyStoppingState  # noqa: E402

CLASS_NAMES = (
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
)
BLOCK_PATTERN = re.compile(r"^subject_(\d+)_block_\d+_(\d+)_(\d+)$")


def load_experiment29_helpers() -> Any:
    path = PROJECT_ROOT / "scripts" / "29_dsunet_final_protocol_aligned.py"
    spec = importlib.util.spec_from_file_location("experiment29_helpers_for_30", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import shared exact-grid metrics")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E29 = load_experiment29_helpers()


@dataclass(frozen=True)
class FeatureBlock:
    key: str
    subject_id: str
    subset: str
    features: np.ndarray
    centers_50hz: np.ndarray
    labels: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "harnet5_mstcnpp_final.yaml",
    )
    parser.add_argument("--outer-fold", type=int, choices=range(5), default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-groups", type=int, default=4)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime(seed: int, workers: int) -> dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(seed)
    cpu_count = os.cpu_count() or 1
    torch.set_num_threads(cpu_count)
    try:
        torch.set_num_interop_threads(max(1, cpu_count // 2))
    except RuntimeError:
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return {
        "logical_cpu_count": cpu_count,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "feature_loading_workers": min(int(workers), cpu_count),
        "gpu": torch.cuda.get_device_name(0),
        "determinism": "best effort; warnings retained",
    }


def model_from_config(config: dict[str, Any]) -> BehaviorMSTCNPP:
    values = dict(config["model"])
    values.pop("name")
    values.pop("role")
    return BehaviorMSTCNPP(**values)


def validate_model(model: BehaviorMSTCNPP, config: dict[str, Any]) -> None:
    rationale = config["parameter_rationale"]
    if model.temporal_radius != int(rationale["temporal_radius_tokens"]):
        raise AssertionError("MS-TCN++ temporal radius differs from the frozen audit")
    if model.receptive_field != int(rationale["receptive_field_tokens"]):
        raise AssertionError("MS-TCN++ receptive field differs from the frozen audit")
    expected_parameters = config.get("parameter_rationale", {}).get("trainable_parameters")
    if expected_parameters is not None and trainable_parameters(model) != int(expected_parameters):
        raise AssertionError("Unexpected MS-TCN++ parameter count")
    if sum(isinstance(module, torch.nn.Dropout) for module in model.modules()) != 13:
        raise AssertionError("Official-style dropout geometry changed")


def selection_paths(config: dict[str, Any], fold: int) -> tuple[Path, Path]:
    root = PROJECT_ROOT / str(config["data"]["selection_root"]) / f"fold_{fold}"
    return root / "selection_feature_manifest.csv", root / "selection_development_annotation.json"


def final_paths(config: dict[str, Any], fold: int, stage: str) -> tuple[Path, Path]:
    root = PROJECT_ROOT / str(config["data"]["final_cache_root"]) / f"fold_{fold}"
    return root / f"{stage}_manifest.csv", root / f"{stage}_annotation.json"


def verify_cache_contract(config: dict[str, Any], fold: int) -> dict[str, Any]:
    selection_manifest, _ = selection_paths(config, fold)
    actual_selection_hash = sha256_file(selection_manifest)
    expected_selection_hash = str(config["data"]["selection_manifest_sha256"][fold])
    if actual_selection_hash != expected_selection_hash:
        raise AssertionError(f"Fold {fold} selection manifest hash changed")
    index_path = PROJECT_ROOT / str(config["data"]["final_cache_root"]) / "cache_index.json"
    if not index_path.exists():
        metadata_path = PROJECT_ROOT / str(config["data"]["final_cache_root"]) / f"fold_{fold}" / "outer_development_cache_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checks = {
            "status": metadata.get("status") == "PASS",
            "feature_dimension": int(metadata.get("feature_dimension", -1)) == int(config["data"]["feature_dimension"]),
            "feature_grid_seconds": float(metadata.get("feature_grid_seconds", -1)) == float(config["data"]["feature_grid_seconds"]),
            "selection_forbidden": metadata.get("allowed_for_temporal_inner_selection") is False,
            "refit_allowed": metadata.get("allowed_for_temporal_outer_refit") is True,
        }
        if not all(checks.values()):
            raise AssertionError(f"Single-fold HARNet cache contract failed: {checks}")
        return {"selection_manifest_sha256": actual_selection_hash, "final_cache_index_sha256": None, "checks": checks}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    checks = {
        "status": index.get("status") == "IMMUTABLE_COMPLETE",
        "cache_version": index.get("cache_version") == "harnet5_final_v2_global_grid",
        "feature_dimension": int(index.get("feature_dimension", -1)) == int(config["data"]["feature_dimension"]),
        "feature_grid_seconds": float(index.get("feature_grid_seconds", -1)) == float(config["data"]["feature_grid_seconds"]),
        "selection_forbidden": index.get("allowed_for_temporal_inner_selection") is False,
        "refit_allowed": index.get("allowed_for_temporal_outer_refit") is True,
        "test_allowed": index.get("allowed_for_sealed_outer_test") is True,
        "manifest_hash": index.get("manifest_sha256") == str(config["data"]["final_manifest_sha256"]),
        "content_index_hash": index.get("content_index_sha256") == str(config["data"]["final_content_index_sha256"]),
    }
    if not all(checks.values()):
        raise AssertionError(f"Immutable HARNet cache contract failed: {checks}")
    return {
        "selection_manifest_sha256": actual_selection_hash,
        "final_cache_index_sha256": sha256_file(index_path),
        "checks": checks,
    }


def label_centers(key: str, centers: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    match = BLOCK_PATTERN.match(key)
    if match is None:
        raise ValueError(f"Unrecognized block key: {key}")
    block_start = int(match.group(2))
    local_seconds = (centers.astype(np.float64) - block_start) / 50.0
    labels = np.full(len(centers), -100, dtype=np.int64)
    annotations = sorted(record.get("annotations_unshifted", record["annotations"]), key=lambda row: float(row["segment"][0]))
    for index, annotation in enumerate(annotations):
        start, stop = map(float, annotation["segment"])
        if index == len(annotations) - 1:
            mask = (local_seconds >= start - 1e-9) & (local_seconds <= stop + 1e-9)
        else:
            mask = (local_seconds >= start - 1e-9) & (local_seconds < stop - 1e-9)
        labels[mask] = int(annotation["label_id"])
    if np.any(labels < 0) or np.any(labels >= len(CLASS_NAMES)):
        missing = local_seconds[labels < 0]
        raise AssertionError(f"Unlabelled feature centers in {key}: {missing[:5]}")
    return labels


def load_feature_blocks(
    manifest_path: Path,
    annotation_path: Path,
    workers: int,
    allowed_subsets: set[str] | None = None,
    verify_feature_hashes: bool = True,
) -> list[FeatureBlock]:
    manifest = pd.read_csv(manifest_path, dtype={"subject_id": str})
    if allowed_subsets is not None:
        manifest = manifest[manifest["subset"].astype(str).isin(allowed_subsets)].copy()
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))["database"]
    if set(manifest["key"].astype(str)) - set(annotation):
        raise AssertionError("Feature manifest contains blocks absent from its annotation")

    def load_row(row: dict[str, Any]) -> FeatureBlock:
        path = Path(str(row["feature_file"]))
        if verify_feature_hashes and sha256_file(path) != str(row["feature_sha256"]):
            raise AssertionError(f"Feature hash changed: {path}")
        values = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if values.ndim != 2:
            raise AssertionError(f"Invalid feature rank in {path}: {values.shape}")
        if values.shape[0] == int(row["feature_dim"]):
            values = values.T
        if values.shape != (int(row["feature_steps"]), int(row["feature_dim"])):
            raise AssertionError(f"Feature shape mismatch in {path}: {values.shape}")
        first = int(row["first_center_sample_50hz"])
        centers = first + np.arange(len(values), dtype=np.int64) * 25
        if int(centers[-1]) != int(row["last_center_sample_50hz"]):
            raise AssertionError(f"Feature coordinate mismatch in {path}")
        key = str(row["key"])
        labels = label_centers(key, centers, annotation[key])
        return FeatureBlock(
            key=key,
            subject_id=str(row["subject_id"]),
            subset=str(
                row.get(
                    "subset",
                    row.get("downstream_refit_subset", row.get("stage", "unknown")),
                )
            ),
            features=np.ascontiguousarray(values),
            centers_50hz=centers,
            labels=labels,
        )

    rows = manifest.sort_values(["subject_id", "key"]).to_dict("records")
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        blocks = list(executor.map(load_row, rows))
    if not blocks:
        raise AssertionError("No HARNet feature blocks were loaded")
    return blocks


def class_statistics(blocks: Iterable[FeatureBlock], maximum: float) -> dict[str, Any]:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    for block in blocks:
        counts += np.bincount(block.labels, minlength=len(CLASS_NAMES))[: len(CLASS_NAMES)]
    if np.any(counts == 0):
        raise AssertionError(f"Training feature blocks lack a class: {counts.tolist()}")
    weights = np.sqrt(counts.sum() / (5.0 * counts.astype(np.float64)))
    weights /= weights.mean()
    weights = np.clip(weights, 1.0 / maximum, maximum)
    weights /= weights.mean()
    return {"class_counts": counts.tolist(), "class_weights": weights.astype(np.float32).tolist()}


def stage_loss_sums(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    smoothing_clip: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    classification = logits.sum() * 0.0
    smoothing = logits.sum() * 0.0
    for stage in logits:
        classification += F.cross_entropy(stage.float(), target, weight=class_weights, reduction="sum")
        if target.shape[1] > 1:
            log_probability = F.log_softmax(stage.float(), dim=1)
            smoothing += (
                log_probability[:, :, 1:] - log_probability.detach()[:, :, :-1]
            ).square().clamp(max=smoothing_clip).sum()
    stages = int(logits.shape[0])
    return classification / stages, smoothing / stages


def train_epoch(
    model: BehaviorMSTCNPP,
    blocks: list[FeatureBlock],
    optimiser: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    config: dict[str, Any],
    epoch: int,
    seed: int,
    maximum_groups: int | None = None,
) -> dict[str, float]:
    model.train()
    rng = np.random.default_rng(seed + epoch)
    order = rng.permutation(len(blocks)).tolist()
    accumulation = int(config["training"]["gradient_accumulation_blocks"])
    groups = [order[index : index + accumulation] for index in range(0, len(order), accumulation)]
    if maximum_groups is not None:
        groups = groups[: int(maximum_groups)]
    started = perf_counter()
    loss_total = classification_total = smoothing_total = 0.0
    tokens_total = 0
    for group in groups:
        group_tokens = sum(len(blocks[index].labels) for index in group)
        group_pairs = sum(max(0, len(blocks[index].labels) - 1) for index in group)
        optimiser.zero_grad(set_to_none=True)
        group_classification = 0.0
        group_smoothing = 0.0
        for index in group:
            block = blocks[index]
            features = torch.from_numpy(block.features.T).unsqueeze(0).cuda(non_blocking=True)
            target = torch.from_numpy(block.labels).unsqueeze(0).cuda(non_blocking=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=bool(config["training"]["automatic_mixed_precision"]),
            ):
                logits = model(features)
                classification_sum, smoothing_sum = stage_loss_sums(
                    logits,
                    target,
                    class_weights,
                    float(config["training"]["temporal_smoothing_clip"]),
                )
                classification = classification_sum / group_tokens
                smoothing = smoothing_sum / max(1, group_pairs * int(logits.shape[2]))
                loss = classification + float(config["training"]["temporal_smoothing_weight"]) * smoothing
            loss.backward()
            group_classification += float(classification.detach())
            group_smoothing += float(smoothing.detach())
            del features, target, logits
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["gradient_clip_norm"]))
        optimiser.step()
        group_loss = group_classification + float(config["training"]["temporal_smoothing_weight"]) * group_smoothing
        loss_total += group_loss * group_tokens
        classification_total += group_classification * group_tokens
        smoothing_total += group_smoothing * group_tokens
        tokens_total += group_tokens
    torch.cuda.synchronize()
    return {
        "loss": loss_total / tokens_total,
        "classification_loss": classification_total / tokens_total,
        "smoothing_loss": smoothing_total / tokens_total,
        "blocks": float(sum(len(group) for group in groups)),
        "optimizer_steps": float(len(groups)),
        "tokens": float(tokens_total),
        "seconds": perf_counter() - started,
    }


@torch.inference_mode()
def infer_blocks(model: BehaviorMSTCNPP, blocks: list[FeatureBlock], config: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    model.eval()
    rows: list[pd.DataFrame] = []
    started = perf_counter()
    for block in blocks:
        values = torch.from_numpy(block.features.T).unsqueeze(0).cuda(non_blocking=True)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=bool(config["training"]["automatic_mixed_precision"]),
        ):
            logits = model(values)[-1]
        probability = torch.softmax(logits.float(), dim=1)[0].T.cpu().numpy()
        if not np.allclose(probability.sum(axis=1), 1.0, atol=2e-4):
            raise AssertionError("MS-TCN++ probabilities are not normalized")
        frame = pd.DataFrame(
            {
                "subject_id": int(block.subject_id),
                "block_id": block.key,
                "center_sample_50hz": block.centers_50hz,
                "y_true": block.labels,
                "y_pred": probability.argmax(axis=1),
            }
        )
        for class_id in range(len(CLASS_NAMES)):
            frame[f"prob_class_{class_id}"] = probability[:, class_id]
        rows.append(frame)
        del values, logits
    torch.cuda.synchronize()
    return pd.concat(rows, ignore_index=True), perf_counter() - started


def participant_macro_f1(frame: pd.DataFrame) -> float:
    scores = []
    for _, group in frame.groupby("subject_id"):
        truth = group["y_true"].to_numpy(dtype=np.int64)
        prediction = group["y_pred"].to_numpy(dtype=np.int64)
        scores.append(f1_score(truth, prediction, labels=np.unique(truth), average="macro", zero_division=0))
    return float(np.mean(scores))


def warmup_lr(epoch: int, epochs: int, base: float, start_fraction: float) -> float:
    if epochs <= 1:
        return base
    fraction = (epoch - 1) / (epochs - 1)
    return base * (start_fraction + fraction * (1.0 - start_fraction))


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_optimizer(model: BehaviorMSTCNPP, config: dict[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )


def selection_stage(
    fold: int,
    config: dict[str, Any],
    output: Path,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    fold_dir = output / f"outer_fold_{fold}"
    selection_dir = fold_dir / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    summary_path = selection_dir / "selection_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    fold_seed = int(config["training"]["seed"]) + fold * 1000
    set_seed(fold_seed)
    split = load_frozen_timing_split(
        PROJECT_ROOT / str(config["data"]["outer_folds_csv"]),
        PROJECT_ROOT / str(config["data"]["inner_folds_csv"]),
        outer_test_fold=fold,
        inner_validation_fold=int(config["data"]["inner_validation_fold"]),
    )
    manifest_path, annotation_path = selection_paths(config, fold)
    blocks = load_feature_blocks(
        manifest_path,
        annotation_path,
        int(runtime["feature_loading_workers"]),
        allowed_subsets={"Training", "Validation"},
    )
    training_subjects = {str(value) for value in split.train_subjects}
    validation_subjects = {str(value) for value in split.validation_subjects}
    training_blocks = [block for block in blocks if block.subset == "Training"]
    validation_blocks = [block for block in blocks if block.subset == "Validation"]
    if {block.subject_id for block in training_blocks} != training_subjects:
        raise AssertionError("Selection training subjects differ from the frozen split")
    if {block.subject_id for block in validation_blocks} != validation_subjects:
        raise AssertionError("Selection validation subjects differ from the frozen split")
    statistics = class_statistics(training_blocks, float(config["training"]["class_weight_maximum"]))
    write_json(
        selection_dir / "preparation_summary.json",
        {
            "training_subjects": len(training_subjects),
            "validation_subjects": len(validation_subjects),
            "outer_test_subjects_not_loaded": len(split.outer_test_subjects),
            "training_blocks": len(training_blocks),
            "validation_blocks": len(validation_blocks),
            "training_tokens": int(sum(len(block.labels) for block in training_blocks)),
            "validation_tokens": int(sum(len(block.labels) for block in validation_blocks)),
            **statistics,
        },
    )
    model = model_from_config(config).cuda()
    validate_model(model, config)
    initial_hash = state_sha256(model)
    optimiser = make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="max",
        factor=float(config["training"]["scheduler_factor"]),
        patience=int(config["training"]["scheduler_patience"]),
        threshold=float(config["training"]["meaningful_macro_f1_delta"]),
        threshold_mode="abs",
        min_lr=float(config["training"]["minimum_learning_rate"]),
    )
    stopping = EarlyStoppingState(
        patience=int(config["training"]["early_stopping_patience"]),
        min_delta=float(config["training"]["meaningful_macro_f1_delta"]),
    )
    history_path = selection_dir / "selection_history.csv"
    last_path = selection_dir / "selection_last.pt"
    best_path = selection_dir / "selection_best.pt"
    history: list[dict[str, Any]] = []
    start_epoch = 1
    if last_path.exists() and history_path.exists():
        payload = torch.load(last_path, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"])
        optimiser.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        stopping.best_score = float(payload["stopping"]["best_score"])
        stopping.best_epoch = int(payload["stopping"]["best_epoch"])
        stopping.bad_epochs = int(payload["stopping"]["bad_epochs"])
        start_epoch = int(payload["epoch"]) + 1
        history = pd.read_csv(history_path).to_dict("records")
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    warmup_epochs = int(config["training"]["warmup_epochs"])
    started = perf_counter()
    stop_reason = "maximum_epochs"
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, int(config["training"]["maximum_epochs"]) + 1):
        if epoch <= warmup_epochs:
            lr = warmup_lr(
                epoch,
                warmup_epochs,
                float(config["training"]["learning_rate"]),
                float(config["training"]["warmup_start_fraction"]),
            )
            for group in optimiser.param_groups:
                group["lr"] = lr
        learning_rate_used = float(optimiser.param_groups[0]["lr"])
        train_result = train_epoch(model, training_blocks, optimiser, weights, config, epoch, fold_seed)
        validation_frame, validation_seconds = infer_blocks(model, validation_blocks, config)
        validation_score = participant_macro_f1(validation_frame)
        count_patience = epoch > warmup_epochs
        improved = stopping.update(validation_score, epoch, count_patience)
        before_scheduler = float(optimiser.param_groups[0]["lr"])
        if count_patience:
            scheduler.step(validation_score)
        after_scheduler = float(optimiser.param_groups[0]["lr"])
        if improved:
            save_checkpoint(
                best_path,
                {
                    "epoch": epoch,
                    "validation_participant_macro_f1": validation_score,
                    "model_state": model.state_dict(),
                    "initial_state_sha256": initial_hash,
                },
            )
        row = {
            "outer_fold": fold,
            "epoch": epoch,
            "phase": "warmup" if epoch <= warmup_epochs else "scheduled",
            "learning_rate_used": learning_rate_used,
            "learning_rate_after_scheduler": after_scheduler,
            "train_loss": train_result["loss"],
            "train_classification_loss": train_result["classification_loss"],
            "train_smoothing_loss": train_result["smoothing_loss"],
            "validation_participant_macro_f1": validation_score,
            "meaningful_improvement": improved,
            "bad_epochs": stopping.bad_epochs,
            "best_epoch": stopping.best_epoch,
            "best_validation_participant_macro_f1": stopping.best_score,
            "train_seconds": train_result["seconds"],
            "validation_seconds": validation_seconds,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        save_checkpoint(
            last_path,
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimiser.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "stopping": {
                    "best_score": stopping.best_score,
                    "best_epoch": stopping.best_epoch,
                    "bad_epochs": stopping.bad_epochs,
                },
            },
        )
        print(
            f"[fold {fold} selection] epoch={epoch:03d} loss={train_result['loss']:.4f} "
            f"val_macro={validation_score:.4f} lr={before_scheduler:.2e}->{after_scheduler:.2e} "
            f"bad={stopping.bad_epochs}/{stopping.patience} "
            f"seconds={train_result['seconds'] + validation_seconds:.1f}",
            flush=True,
        )
        if count_patience and stopping.should_stop:
            stop_reason = "early_stopping"
            break
    if not best_path.exists():
        raise RuntimeError("Selection did not create an MS-TCN++ best checkpoint")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    summary = {
        "status": "PASS",
        "stage": "inner_selection",
        "outer_fold": fold,
        "best_epoch": int(best["epoch"]),
        "best_validation_participant_macro_f1": float(best["validation_participant_macro_f1"]),
        "epochs_completed": int(history[-1]["epoch"]),
        "stop_reason": stop_reason,
        "initial_state_sha256": initial_hash,
        "selection_feature_manifest_sha256": sha256_file(manifest_path),
        "outer_test_sensor_or_annotation_loaded": False,
        "elapsed_seconds": perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    write_json(summary_path, summary)
    del model, optimiser, blocks, training_blocks, validation_blocks
    torch.cuda.empty_cache()
    return summary


def event(events: list[dict[str, str]], name: str, path: Path | None = None) -> None:
    row = {"event": name, "utc": utc_now()}
    if path is not None:
        row["path"] = str(path.resolve())
    events.append(row)


def refit_and_test(
    fold: int,
    config: dict[str, Any],
    output: Path,
    runtime: dict[str, Any],
    selection: dict[str, Any],
) -> pd.DataFrame:
    fold_dir = output / f"outer_fold_{fold}"
    complete = fold_dir / "_COMPLETE"
    prediction_path = fold_dir / "oof_predictions.csv"
    if complete.exists() and prediction_path.exists():
        return pd.read_csv(prediction_path)
    history = pd.read_csv(fold_dir / "selection" / "selection_history.csv")
    locked_epoch = int(selection["best_epoch"])
    lr_path = history.set_index("epoch").loc[list(range(1, locked_epoch + 1)), "learning_rate_used"].astype(float).tolist()
    fold_seed = int(config["training"]["seed"]) + fold * 1000
    set_seed(fold_seed)
    model = model_from_config(config).cuda()
    validate_model(model, config)
    initial_hash = state_sha256(model)
    if initial_hash != selection["initial_state_sha256"]:
        raise AssertionError("Refit did not restart from the selection initialization")
    optimiser = make_optimizer(model, config)
    development_manifest, development_annotation = final_paths(config, fold, "outer_development")
    development_blocks = load_feature_blocks(
        development_manifest,
        development_annotation,
        int(runtime["feature_loading_workers"]),
    )
    split = load_frozen_timing_split(
        PROJECT_ROOT / str(config["data"]["outer_folds_csv"]),
        PROJECT_ROOT / str(config["data"]["inner_folds_csv"]),
        outer_test_fold=fold,
        inner_validation_fold=int(config["data"]["inner_validation_fold"]),
    )
    expected_development = {str(value) for value in split.train_subjects + split.validation_subjects}
    if {block.subject_id for block in development_blocks} != expected_development:
        raise AssertionError("Final refit features do not cover every outer-development participant")
    statistics = class_statistics(development_blocks, float(config["training"]["class_weight_maximum"]))
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    refit_history_path = fold_dir / "refit_history.csv"
    last_path = fold_dir / "refit_last.pt"
    final_path = fold_dir / "mstcnpp_final.pt"
    refit_history: list[dict[str, Any]] = []
    start_epoch = 1
    if last_path.exists() and refit_history_path.exists() and not final_path.exists():
        payload = torch.load(last_path, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"])
        optimiser.load_state_dict(payload["optimizer_state"])
        start_epoch = int(payload["epoch"]) + 1
        refit_history = pd.read_csv(refit_history_path).to_dict("records")
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    if not final_path.exists():
        for epoch in range(start_epoch, locked_epoch + 1):
            for group in optimiser.param_groups:
                group["lr"] = lr_path[epoch - 1]
            result = train_epoch(model, development_blocks, optimiser, weights, config, epoch, fold_seed)
            refit_history.append(
                {
                    "outer_fold": fold,
                    "epoch": epoch,
                    "learning_rate_used": lr_path[epoch - 1],
                    "train_loss": result["loss"],
                    "train_classification_loss": result["classification_loss"],
                    "train_smoothing_loss": result["smoothing_loss"],
                    "train_seconds": result["seconds"],
                }
            )
            pd.DataFrame(refit_history).to_csv(refit_history_path, index=False)
            save_checkpoint(
                last_path,
                {"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimiser.state_dict()},
            )
            print(
                f"[fold {fold} refit] epoch={epoch:03d}/{locked_epoch:03d} "
                f"loss={result['loss']:.4f} lr={lr_path[epoch - 1]:.2e} seconds={result['seconds']:.1f}",
                flush=True,
            )
        save_checkpoint(
            final_path,
            {
                "outer_fold": fold,
                "locked_epoch": locked_epoch,
                "model_state": model.state_dict(),
                "initial_state_sha256": initial_hash,
                "selection_feature_manifest_sha256": selection["selection_feature_manifest_sha256"],
                "final_development_manifest_sha256": sha256_file(development_manifest),
            },
        )
    else:
        payload = torch.load(final_path, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"])
    checkpoint_hash = sha256_file(final_path)
    events: list[dict[str, str]] = []
    event(events, "final_checkpoint_saved", final_path)
    del development_blocks

    # Sealed-test material is deliberately first opened below this checkpoint boundary.
    test_manifest, test_annotation = final_paths(config, fold, "outer_test")
    event(events, "sealed_test_annotation_opened", test_annotation)
    test_blocks = load_feature_blocks(
        test_manifest,
        test_annotation,
        int(runtime["feature_loading_workers"]),
    )
    event(events, "sealed_test_features_opened", test_manifest)
    reference_path = PROJECT_ROOT / str(config["data"]["final_reference_oof"])
    reference = pd.read_csv(reference_path)
    reference = reference[reference["outer_fold"] == fold].copy()
    event(events, "sealed_test_reference_opened", reference_path)
    expected_test = {str(value) for value in split.outer_test_subjects}
    if {block.subject_id for block in test_blocks} != expected_test:
        raise AssertionError("Sealed-test features differ from the frozen outer fold")
    raw_prediction, inference_seconds = infer_blocks(model, test_blocks, config)
    keys = ["subject_id", "block_id", "center_sample_50hz"]
    probability_columns = [f"prob_class_{class_id}" for class_id in range(len(CLASS_NAMES))]
    combined = reference.drop(columns=["model", "y_pred"] + probability_columns).merge(
        raw_prediction[keys + ["y_true", "y_pred"] + probability_columns],
        on=keys,
        how="outer",
        suffixes=("_reference", "_model"),
        indicator=True,
        validate="one_to_one",
    )
    if not (combined["_merge"] == "both").all():
        raise AssertionError("MS-TCN++ sealed prediction grid is not exact")
    if not (combined["y_true_reference"] == combined["y_true_model"]).all():
        raise AssertionError("MS-TCN++ annotation truth differs from the locked reference")
    combined["y_true"] = combined.pop("y_true_reference").astype(int)
    combined.drop(columns=["y_true_model", "_merge"], inplace=True)
    combined["model"] = "HARNet5_final_MS-TCN++"
    combined.sort_values(keys).to_csv(prediction_path, index=False)
    write_json(fold_dir / "test_access_events.json", events)
    refit_summary = {
        "status": "PASS",
        "outer_fold": fold,
        "locked_epoch": locked_epoch,
        "full_outer_refit": True,
        "development_subjects": len(expected_development),
        "development_blocks": int(len(pd.read_csv(development_manifest))),
        "test_subjects": len(expected_test),
        "test_blocks": len(test_blocks),
        "test_predictions": len(combined),
        "final_checkpoint_sha256": checkpoint_hash,
        "initial_state_sha256": initial_hash,
        "lr_trajectory_replayed_exactly": True,
        "test_opened_after_checkpoint": True,
        "raw_predictions_no_postprocessing": True,
        "inference_seconds": inference_seconds,
        "elapsed_seconds": perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    write_json(fold_dir / "refit_summary.json", refit_summary)
    complete.write_text("PASS\n", encoding="utf-8")
    del model, optimiser, test_blocks
    torch.cuda.empty_cache()
    return pd.read_csv(prediction_path)


def bootstrap_metric(frame: pd.DataFrame, column: str, seed: int, replicates: int) -> dict[str, float | int]:
    return E29.bootstrap_mean(frame[column].to_numpy(dtype=np.float64), seed, replicates)


def aggregate(config: dict[str, Any], output: Path, folds: list[pd.DataFrame]) -> None:
    oof = pd.concat(folds, ignore_index=True).sort_values(
        ["subject_id", "block_id", "center_sample_50hz"]
    ).reset_index(drop=True)
    keys = ["subject_id", "block_id", "center_sample_50hz"]
    if oof.duplicated(keys).any() or oof["subject_id"].nunique() != 48:
        raise AssertionError("Invalid Experiment-30 OOF coverage")
    oof_path = output / "harnet5_mstcnpp_final_oof_predictions.csv"
    oof.to_csv(oof_path, index=False)
    reference = pd.read_csv(PROJECT_ROOT / str(config["data"]["final_reference_oof"]), usecols=keys + ["outer_fold", "y_true"])
    exact = oof.merge(reference, on=keys, how="outer", suffixes=("_model", "_reference"), indicator=True)
    both = exact["_merge"] == "both"
    grid = {
        "status": "PASS",
        "model_rows": len(oof),
        "reference_rows": len(reference),
        "shared_rows": int(both.sum()),
        "model_only_rows": int((exact["_merge"] == "left_only").sum()),
        "reference_only_rows": int((exact["_merge"] == "right_only").sum()),
        "truth_mismatches": int((both & (exact["y_true_model"] != exact["y_true_reference"])).sum()),
        "fold_mismatches": int((both & (exact["outer_fold_model"] != exact["outer_fold_reference"])).sum()),
    }
    if grid != {**grid, "status": "PASS"} or any(grid[name] for name in ("model_only_rows", "reference_only_rows", "truth_mismatches", "fold_mismatches")):
        raise AssertionError(f"Final common grid mismatch: {grid}")
    write_json(output / "common_grid_validation.json", grid)
    participants = E29.participant_metrics(oof)
    participants.to_csv(output / "participant_metrics.csv", index=False)
    metric_columns = (
        "frame_macro_f1_present_classes",
        "frame_balanced_accuracy",
        "segment_f1_10",
        "segment_f1_25",
        "segment_f1_50",
        "segment_edit_score",
    )
    replicates = int(config["evaluation"]["participant_bootstrap_replicates"])
    bootstrap = {
        column: bootstrap_metric(participants, column, int(config["training"]["seed"]) + index, replicates)
        for index, column in enumerate(metric_columns)
    }
    write_json(output / "participant_bootstrap_metrics.json", bootstrap)
    truth = oof["y_true"].to_numpy(dtype=np.int64)
    prediction = oof["y_pred"].to_numpy(dtype=np.int64)
    precision, recall, class_f1, support = precision_recall_fscore_support(truth, prediction, labels=range(5), zero_division=0)
    pd.DataFrame(
        {"class_id": range(5), "class_name": CLASS_NAMES, "precision": precision, "recall": recall, "f1": class_f1, "support": support}
    ).to_csv(output / "per_class_metrics.csv", index=False)
    pd.DataFrame(confusion_matrix(truth, prediction, labels=range(5)), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(output / "confusion_matrix.csv")
    purity_rows = []
    for stratum in config["evaluation"]["purity_strata"]:
        group = oof[oof["purity_stratum"] == stratum]
        purity_rows.append(
            {
                "purity_stratum": stratum,
                "n_predictions": len(group),
                "macro_f1_all_classes": float(f1_score(group["y_true"], group["y_pred"], labels=range(5), average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(group["y_true"], group["y_pred"])),
            }
        )
    pd.DataFrame(purity_rows).to_csv(output / "purity_stratum_metrics.csv", index=False)
    refits = [json.loads((output / f"outer_fold_{fold}" / "refit_summary.json").read_text(encoding="utf-8")) for fold in range(5)]
    selections = [json.loads((output / f"outer_fold_{fold}" / "selection" / "selection_summary.json").read_text(encoding="utf-8")) for fold in range(5)]
    summary = {
        "status": "PASS",
        "experiment": "30_harnet5_mstcnpp_final",
        "completed_utc": utc_now(),
        "subjects": 48,
        "oof_predictions": len(oof),
        "exact_final_common_grid": grid,
        "participant_macro_f1": bootstrap["frame_macro_f1_present_classes"],
        "participant_balanced_accuracy": bootstrap["frame_balanced_accuracy"],
        "participant_segment_f1_10": bootstrap["segment_f1_10"],
        "participant_segment_f1_25": bootstrap["segment_f1_25"],
        "participant_segment_f1_50": bootstrap["segment_f1_50"],
        "participant_edit_score": bootstrap["segment_edit_score"],
        "pooled_frame_macro_f1": float(f1_score(truth, prediction, labels=range(5), average="macro", zero_division=0)),
        "pooled_frame_balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "locked_epochs": [int(row["best_epoch"]) for row in selections],
        "full_outer_refit": all(bool(row["full_outer_refit"]) for row in refits),
        "raw_predictions_no_postprocessing": True,
        "test_access_protocol": "sealed annotation/features/reference opened after final checkpoint",
        "wall_seconds_sum_selection_and_refit_test": float(sum(row["elapsed_seconds"] for row in selections + refits)),
        "oof_sha256": sha256_file(oof_path),
        "official_repository_commit": str(config["upstream"]["commit"]),
    }
    write_json(output / "experiment_summary.json", summary)
    (output / "_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def run_preflight(config: dict[str, Any], output: Path, runtime: dict[str, Any], groups: int) -> None:
    fold = 0
    cache = verify_cache_contract(config, fold)
    manifest, annotation = selection_paths(config, fold)
    blocks = load_feature_blocks(
        manifest,
        annotation,
        int(runtime["feature_loading_workers"]),
        allowed_subsets={"Training"},
    )
    statistics = class_statistics(blocks, float(config["training"]["class_weight_maximum"]))
    set_seed(int(config["training"]["seed"]))
    model = model_from_config(config).cuda()
    validate_model(model, config)
    optimiser = make_optimizer(model, config)
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    measured = train_epoch(model, blocks, optimiser, weights, config, 1, int(config["training"]["seed"]), maximum_groups=groups)
    probe_length = 181
    model.eval()
    probe = torch.randn(1, 512, probe_length, device="cuda", requires_grad=True)
    center = probe_length // 2
    model(probe)[-1, 0, :, center].sum().backward()
    support = torch.nonzero(probe.grad.abs().sum(dim=(0, 1)) > 1e-12, as_tuple=False).flatten().cpu().numpy()
    validation_probe, inference_seconds = infer_blocks(model, blocks[:2], config)
    projected_epoch = measured["seconds"] / measured["blocks"] * len(blocks)
    payload = {
        "status": "PASS",
        "outer_test_feature_annotation_or_reference_loaded": False,
        "cache_contract": cache,
        "training_subjects": len({block.subject_id for block in blocks}),
        "training_blocks": len(blocks),
        "training_tokens": int(sum(len(block.labels) for block in blocks)),
        "all_classes_present": all(value > 0 for value in statistics["class_counts"]),
        "parameters": trainable_parameters(model),
        "temporal_radius_tokens": model.temporal_radius,
        "receptive_field_tokens": model.receptive_field,
        "receptive_field_seconds": model.receptive_field * float(config["data"]["feature_grid_seconds"]),
        "observed_gradient_support_first": int(support[0]),
        "observed_gradient_support_last": int(support[-1]),
        "observed_gradient_support_span": int(support[-1] - support[0] + 1),
        "dropout_layers": sum(isinstance(module, torch.nn.Dropout) for module in model.modules()),
        "measured_blocks": int(measured["blocks"]),
        "measured_optimizer_steps": int(measured["optimizer_steps"]),
        "measured_train_seconds": measured["seconds"],
        "projected_train_epoch_seconds": projected_epoch,
        "two_block_inference_seconds": inference_seconds,
        "projected_validation_epoch_seconds": inference_seconds / 2 * max(1, len(blocks) // 2),
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "probabilities_finite": bool(np.isfinite(validation_probe[[f"prob_class_{i}" for i in range(len(CLASS_NAMES))]].to_numpy()).all()),
        "probabilities_sum_to_one": bool(np.allclose(validation_probe[[f"prob_class_{i}" for i in range(len(CLASS_NAMES))]].sum(axis=1), 1.0, atol=2e-4)),
        "physical_batch_size": 1,
        "gradient_accumulation_blocks": int(config["training"]["gradient_accumulation_blocks"]),
    }
    if payload["observed_gradient_support_span"] > model.receptive_field:
        raise AssertionError("Empirical receptive field exceeds the analytical bound")
    if not payload["probabilities_finite"] or not payload["probabilities_sum_to_one"]:
        raise AssertionError("Preflight probabilities failed")
    write_json(output / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def main() -> None:
    global CLASS_NAMES
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    CLASS_NAMES = tuple(config.get("evaluation", {}).get("class_names", CLASS_NAMES))
    E29.CLASS_NAMES = CLASS_NAMES
    output = PROJECT_ROOT / str(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 30 requires CUDA")
    if os.environ.get("CONDA_DEFAULT_ENV") != str(config["compute"]["environment"]):
        raise RuntimeError("Experiment 30 must run in the torch2 environment")
    runtime = configure_runtime(int(config["training"]["seed"]), int(config["compute"]["feature_loading_workers"]))
    shutil.copy2(config_path, output / "config_snapshot.yaml")
    environment = {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "sklearn": sklearn.__version__,
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "runtime": runtime,
        "config_sha256": sha256_file(config_path),
        "script_sha256": sha256_file(Path(__file__)),
        "official_repository_commit": str(config["upstream"]["commit"]),
    }
    write_json(output / "environment.json", environment)
    if args.preflight:
        run_preflight(config, output, runtime, int(args.preflight_groups))
        return
    if not (output / "preflight.json").exists():
        raise RuntimeError("A passing preflight is required before Experiment-30 training")
    preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
    if preflight.get("status") != "PASS" or preflight.get("outer_test_feature_annotation_or_reference_loaded") is not False:
        raise RuntimeError("Experiment-30 preflight is not valid")
    folds = [args.outer_fold] if args.outer_fold is not None else list(range(5))
    predictions: list[pd.DataFrame] = []
    for fold in folds:
        verify_cache_contract(config, int(fold))
        selection = selection_stage(int(fold), config, output, runtime)
        predictions.append(refit_and_test(int(fold), config, output, runtime, selection))
    if args.outer_fold is None:
        aggregate(config, output, predictions)


if __name__ == "__main__":
    main()
