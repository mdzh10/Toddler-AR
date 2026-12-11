"""Experiment 29: canonical paper-faithful dense DSU-Net with full outer refit."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import random
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import yaml
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.deep_data import (  # noqa: E402
    IGNORE_INDEX,
    SubjectTimeline,
    load_frozen_timing_split,
    load_timelines,
    seed_worker,
)
from toddler_ar.deep_models import (  # noqa: E402
    BehaviorPaperDSUNet,
    trainable_parameters,
)
from toddler_ar.deep_training import (  # noqa: E402
    EarlyStoppingState,
    assign_purity_stratum,
)
from toddler_ar.sequence_evaluation import (  # noqa: E402
    normalized_edit_score,
    run_length_segments,
    segment_f1_counts,
)

CLASS_NAMES = (
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
)


def _load_experiment10_helpers() -> Any:
    """Reuse audited metric helpers without changing Experiment 10."""

    path = PROJECT_ROOT / "scripts" / "10_train_mstcnpp_behavior.py"
    spec = importlib.util.spec_from_file_location("experiment10_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dense evaluation helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E10 = _load_experiment10_helpers()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dsunet_final_protocol_aligned.yaml",
    )
    parser.add_argument("--outer-fold", type=int, choices=range(5), default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-batches", type=int, default=24)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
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
        "dataloader_workers": min(int(workers), cpu_count),
        "gpu": torch.cuda.get_device_name(0),
        "determinism": "best effort; warnings retained",
    }


def load_annotation(path: Path, expected_subjects: set[str]) -> dict[str, dict[str, Any]]:
    annotation = json.loads(path.read_text(encoding="utf-8"))
    database = {
        str(block_id): record
        for block_id, record in annotation["database"].items()
        if str(record["subject_id"]) in expected_subjects
    }
    observed = {str(record["subject_id"]) for record in database.values()}
    if observed != expected_subjects:
        raise AssertionError(
            f"Annotation subjects differ: expected={sorted(expected_subjects)}, "
            f"observed={sorted(observed)}"
        )
    return database


def aligned_centres(start: int, stop: int, support_half: int, hop: int) -> range:
    first = ((start + support_half + hop - 1) // hop) * hop
    last = stop - support_half
    return range(first, last + 1, hop) if first <= last else range(0)


class BlockDenseCentralChunkDataset(Dataset):
    """Exact-50%-overlap chunks contained within locked annotation blocks."""

    def __init__(
        self,
        timelines: dict[str, SubjectTimeline],
        database: dict[str, dict[str, Any]],
        mean: np.ndarray,
        standard_deviation: np.ndarray,
        chunk_samples: int,
        hop_samples: int,
        supervision_margin: int,
    ) -> None:
        self.timelines = timelines
        self.database = database
        self.mean = np.asarray(mean, dtype=np.float32)
        self.standard_deviation = np.asarray(standard_deviation, dtype=np.float32)
        self.chunk_samples = int(chunk_samples)
        self.hop_samples = int(hop_samples)
        self.supervision_margin = int(supervision_margin)
        if self.hop_samples * 2 != self.chunk_samples:
            raise ValueError("Training chunks must use exact 50% overlap")
        if self.supervision_margin * 2 >= self.chunk_samples:
            raise ValueError("Supervision margin leaves no central output")
        self.index: list[tuple[str, int, str]] = []
        for block_id, record in sorted(
            database.items(),
            key=lambda item: (
                int(item[1]["subject_id"]),
                int(item[1]["source_start_sample"]),
            ),
        ):
            subject = str(record["subject_id"])
            start = int(record["source_start_sample"])
            stop = int(record["source_end_sample_exclusive"])
            if stop - start < self.chunk_samples:
                continue
            for chunk_start in range(
                start, stop - self.chunk_samples + 1, self.hop_samples
            ):
                center = slice(
                    chunk_start + self.supervision_margin,
                    chunk_start + self.chunk_samples - self.supervision_margin,
                )
                if timelines[subject].valid[center].any():
                    self.index.append((subject, chunk_start, block_id))
        if not self.index:
            raise ValueError("No block-safe dense chunks were generated")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        subject, start, block_id = self.index[index]
        stop = start + self.chunk_samples
        record = self.database[block_id]
        if start < int(record["source_start_sample"]) or stop > int(
            record["source_end_sample_exclusive"]
        ):
            raise AssertionError("Dense training chunk crossed an annotation block")
        timeline = self.timelines[subject]
        acceleration = (
            (timeline.acceleration[start:stop] - self.mean)
            / self.standard_deviation
        ).T.copy()
        target = timeline.behaviour[start:stop].copy()
        target[~timeline.valid[start:stop]] = IGNORE_INDEX
        target[: self.supervision_margin] = IGNORE_INDEX
        target[-self.supervision_margin :] = IGNORE_INDEX
        return torch.from_numpy(acceleration), torch.from_numpy(target)


def build_loader(
    dataset: Dataset,
    batch_size: int,
    training: bool,
    workers: int,
    config: dict[str, Any],
    seed: int,
) -> DataLoader:
    compute = config["compute"]
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=training,
        num_workers=int(workers),
        pin_memory=bool(compute["pin_memory"]),
        persistent_workers=bool(compute["persistent_workers"]) and workers > 0,
        prefetch_factor=int(compute["prefetch_factor"]) if workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )


def model_from_config(config: dict[str, Any]) -> BehaviorPaperDSUNet:
    values = dict(config["model"])
    for key in ("name", "role", "reference", "implementation"):
        values.pop(key)
    return BehaviorPaperDSUNet(**values)


def validate_geometry(model: BehaviorPaperDSUNet, config: dict[str, Any]) -> None:
    data = config["data"]
    rationale = config["parameter_rationale"]
    training = config["training"]
    chunk = int(data["chunk_samples"])
    overlap = int(data["chunk_overlap_samples"])
    emission = int(data["inference_emission_samples"])
    margin = int(training["supervision_margin_samples"])
    if chunk % 16 or overlap * 2 != chunk or emission != overlap:
        raise ValueError("DSU-Net requires divisible-by-16 chunks and exact 50% overlap")
    if margin != (chunk - emission) // 2 or margin < model.temporal_radius:
        raise ValueError("Central emission margin is incompatible with the model radius")
    if model.temporal_radius != int(rationale["temporal_radius_samples"]):
        raise ValueError("Configured and constructed temporal radii disagree")
    if model.receptive_field != int(rationale["receptive_field_samples"]):
        raise ValueError("Configured and constructed receptive fields disagree")
    forbidden = (torch.nn.GroupNorm, torch.nn.Dropout)
    if any(isinstance(module, forbidden) for module in model.modules()):
        raise AssertionError("Canonical DSU-Net contains a forbidden module")


def dense_loss(
    logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor
) -> torch.Tensor:
    return F.cross_entropy(
        logits.float(), target, weight=class_weights, ignore_index=IGNORE_INDEX
    )


def train_epoch(
    model: BehaviorPaperDSUNet,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    config: dict[str, Any],
    epoch: int,
    seed: int,
    maximum_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    if loader.generator is not None:
        loader.generator.manual_seed(seed + epoch)
    started = perf_counter()
    total = 0.0
    batches = 0
    amp = bool(config["training"]["automatic_mixed_precision"])
    for acceleration, target in loader:
        acceleration = acceleration.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(acceleration)
            loss = dense_loss(logits, target, class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["training"]["gradient_clip_norm"])
        )
        optimiser.step()
        total += float(loss.detach())
        batches += 1
        if maximum_batches is not None and batches >= maximum_batches:
            break
    torch.cuda.synchronize()
    return {
        "loss": total / batches,
        "batches": batches,
        "seconds": perf_counter() - started,
    }


@torch.inference_mode()
def infer_block(
    model: BehaviorPaperDSUNet,
    timeline: SubjectTimeline,
    start: int,
    stop: int,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """Infer one locked block with overlap-save central emission."""

    model.eval()
    data = config["data"]
    training = config["training"]
    chunk = int(data["chunk_samples"])
    emission = int(data["inference_emission_samples"])
    margin = (chunk - emission) // 2
    values = (
        (timeline.acceleration[start:stop] - mean) / standard_deviation
    ).T.astype(np.float32, copy=False)
    sequence = torch.from_numpy(values)
    padded = F.pad(sequence, (margin, margin), mode="replicate")
    probabilities = np.empty((stop - start, len(CLASS_NAMES)), dtype=np.float32)
    starts = list(range(0, stop - start, emission))
    batch_size = int(training["inference_batch_size"])
    for offset in range(0, len(starts), batch_size):
        local_starts = starts[offset : offset + batch_size]
        chunks: list[torch.Tensor] = []
        valid_lengths: list[int] = []
        for local_start in local_starts:
            valid_length = min(emission, stop - start - local_start)
            candidate = padded[:, local_start : local_start + chunk]
            if candidate.shape[1] < chunk:
                candidate = F.pad(
                    candidate, (0, chunk - candidate.shape[1]), mode="replicate"
                )
            chunks.append(candidate)
            valid_lengths.append(valid_length)
        acceleration = torch.stack(chunks).cuda(non_blocking=True)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=bool(training["automatic_mixed_precision"]),
        ):
            logits = model(acceleration)[:, :, margin : margin + emission]
        batch_probability = (
            torch.softmax(logits.float(), dim=1).permute(0, 2, 1).cpu().numpy()
        )
        for index, (local_start, valid_length) in enumerate(
            zip(local_starts, valid_lengths)
        ):
            probabilities[local_start : local_start + valid_length] = (
                batch_probability[index, :valid_length]
            )
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-4):
        raise RuntimeError("Dense probabilities are not normalized")
    return probabilities


@torch.inference_mode()
def infer_database(
    model: BehaviorPaperDSUNet,
    timelines: dict[str, SubjectTimeline],
    database: dict[str, dict[str, Any]],
    statistics: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], float]:
    started = perf_counter()
    num_classes = int(config["model"]["classes"])
    output = {
        subject: np.full((len(timeline.behaviour), num_classes), np.nan, dtype=np.float32)
        for subject, timeline in timelines.items()
    }
    for block_id, record in sorted(database.items()):
        subject = str(record["subject_id"])
        start = int(record["source_start_sample"])
        stop = int(record["source_end_sample_exclusive"])
        output[subject][start:stop] = infer_block(
            model,
            timelines[subject],
            start,
            stop,
            statistics["axis_mean"],
            statistics["axis_std"],
            config,
        )
    torch.cuda.synchronize()
    return output, perf_counter() - started


def common_grid_rows(
    timelines: dict[str, SubjectTimeline],
    database: dict[str, dict[str, Any]],
    probabilities: dict[str, np.ndarray],
    outer_fold: int,
    config: dict[str, Any],
) -> pd.DataFrame:
    sampling_hz = int(config["data"]["sampling_hz"])
    hop = int(round(float(config["data"]["common_prediction_grid_seconds"]) * sampling_hz))
    support_half = int(round(float(config["data"]["common_edge_support_seconds"]) * sampling_hz))
    purity_half = int(round(float(config["evaluation"]["purity_reference_seconds"]) * sampling_hz / 2))
    rows: list[dict[str, Any]] = []
    for block_id, record in sorted(
        database.items(),
        key=lambda item: (int(item[1]["subject_id"]), int(item[1]["source_start_sample"])),
    ):
        subject = str(record["subject_id"])
        start = int(record["source_start_sample"])
        stop = int(record["source_end_sample_exclusive"])
        timeline = timelines[subject]
        for center in aligned_centres(start, stop, support_half, hop):
            if not timeline.valid[center]:
                raise AssertionError(f"Invalid locked-grid target: {block_id}, {center}")
            truth = int(timeline.behaviour[center])
            probability = probabilities[subject][center]
            if not np.isfinite(probability).all():
                raise AssertionError(f"Missing dense probability: {block_id}, {center}")
            local = timeline.behaviour[center - purity_half : center + purity_half]
            row: dict[str, Any] = {
                "subject_id": subject,
                "block_id": block_id,
                "timestamp_seconds": center / sampling_hz,
                "center_sample_50hz": center,
                "outer_fold": outer_fold,
                "model": "DSUNet_final_outer_refit",
                "y_true": truth,
                "y_pred": int(np.argmax(probability)),
                "transient_true": int(timeline.transient[center]),
                "purity_reference_seconds": float(config["evaluation"]["purity_reference_seconds"]),
                "window_purity": float(np.mean(local == truth)),
            }
            for class_id in range(len(CLASS_NAMES)):
                row[f"prob_class_{class_id}"] = float(probability[class_id])
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["purity_stratum"] = assign_purity_stratum(frame["window_purity"].to_numpy())
    return frame


def participant_macro_f1(frame: pd.DataFrame) -> float:
    scores = []
    for _, group in frame.groupby("subject_id"):
        present = np.unique(group["y_true"])
        scores.append(
            f1_score(
                group["y_true"], group["y_pred"], labels=present,
                average="macro", zero_division=0,
            )
        )
    return float(np.mean(scores))


def warmup_lr(epoch: int, epochs: int, base: float, start: float) -> float:
    if epochs <= 1:
        return base
    progress = (epoch - 1) / (epochs - 1)
    return base * (start + (1.0 - start) * progress)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def training_checkpoint(
    epoch: int,
    model: BehaviorPaperDSUNet,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    stopping: EarlyStoppingState | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimiser_state": optimiser.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if stopping is not None:
        payload["early_stopping"] = asdict(stopping)
    return payload


def restore_checkpoint(
    path: Path,
    model: BehaviorPaperDSUNet,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
) -> tuple[int, EarlyStoppingState | None]:
    checkpoint = torch.load(path, map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimiser.load_state_dict(checkpoint["optimiser_state"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state_all"]])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    stopping = (
        EarlyStoppingState(**checkpoint["early_stopping"])
        if "early_stopping" in checkpoint else None
    )
    return int(checkpoint["epoch"]) + 1, stopping


def make_optimizer(model: BehaviorPaperDSUNet, config: dict[str, Any]) -> torch.optim.Optimizer:
    training = config["training"]
    if str(training["optimizer"]) != "Adam":
        raise ValueError("Canonical DSU-Net optimizer is frozen to Adam")
    return torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )


def annotation_paths(config: dict[str, Any], fold: int) -> tuple[Path, Path]:
    root = PROJECT_ROOT / str(config["data"]["final_annotation_root"]) / f"fold_{fold}"
    return root / "outer_development_annotation.json", root / "outer_test_annotation.json"


def selection_stage(
    fold: int,
    config: dict[str, Any],
    fold_directory: Path,
    runtime: dict[str, Any],
) -> tuple[Any, dict[str, SubjectTimeline], dict[str, dict[str, Any]], dict[str, Any]]:
    selection_directory = fold_directory / "selection"
    selection_directory.mkdir(parents=True, exist_ok=True)
    split = load_frozen_timing_split(
        PROJECT_ROOT / str(config["data"]["outer_folds_csv"]),
        PROJECT_ROOT / str(config["data"]["inner_folds_csv"]),
        outer_test_fold=fold,
        inner_validation_fold=int(config["data"]["inner_validation_fold"]),
    )
    development_subjects = tuple(sorted(split.train_subjects + split.validation_subjects))
    development_timelines, load_seconds = load_timelines(
        PROJECT_ROOT / str(config["data"]["timeline_h5"]), development_subjects
    )
    if set(development_timelines) & set(split.outer_test_subjects):
        raise AssertionError("Outer-test timeline entered model selection")
    development_annotation_path, _ = annotation_paths(config, fold)
    development_database = load_annotation(
        development_annotation_path, set(development_subjects)
    )
    training_timelines = {subject: development_timelines[subject] for subject in split.train_subjects}
    validation_timelines = {subject: development_timelines[subject] for subject in split.validation_subjects}
    training_database = {
        block: record for block, record in development_database.items()
        if str(record["subject_id"]) in set(split.train_subjects)
    }
    validation_database = {
        block: record for block, record in development_database.items()
        if str(record["subject_id"]) in set(split.validation_subjects)
    }
    statistics = E10.training_statistics(
        training_timelines, float(config["training"]["class_weight_maximum"])
    )
    dataset = BlockDenseCentralChunkDataset(
        training_timelines,
        training_database,
        statistics["axis_mean"],
        statistics["axis_std"],
        int(config["data"]["chunk_samples"]),
        int(config["data"]["chunk_overlap_samples"]),
        int(config["training"]["supervision_margin_samples"]),
    )
    write_json(
        selection_directory / "preparation_summary.json",
        {
            "h5_load_seconds": load_seconds,
            "training_subjects": list(split.train_subjects),
            "validation_subjects": list(split.validation_subjects),
            "outer_test_subjects_not_loaded": list(split.outer_test_subjects),
            "training_chunks": len(dataset),
            "axis_mean": statistics["axis_mean"].tolist(),
            "axis_std": statistics["axis_std"].tolist(),
            "class_counts": statistics["class_counts"].tolist(),
            "class_weights": statistics["class_weights"].tolist(),
        },
    )
    complete = selection_directory / "_COMPLETE"
    if complete.exists():
        return split, development_timelines, development_database, statistics

    seed = int(config["training"]["seed"]) + fold * 1000
    set_seed(seed)
    loader = build_loader(
        dataset, int(config["training"]["batch_size"]), True,
        int(runtime["dataloader_workers"]), config, seed,
    )
    model = model_from_config(config).cuda()
    validate_geometry(model, config)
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
    class_weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    stopping = EarlyStoppingState(
        patience=int(config["training"]["early_stopping_patience"]),
        min_delta=float(config["training"]["meaningful_macro_f1_delta"]),
    )
    history_path = selection_directory / "training_history.csv"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    last_checkpoint = selection_directory / "last_checkpoint.pt"
    best_checkpoint = selection_directory / "best_checkpoint.pt"
    start_epoch = 1
    if last_checkpoint.exists():
        start_epoch, restored = restore_checkpoint(last_checkpoint, model, optimiser, scheduler)
        if restored is None:
            raise RuntimeError("Selection checkpoint lacks early-stopping state")
        stopping = restored
    warmup_epochs = int(config["training"]["warmup_epochs"])
    stop_reason = "maximum_epochs"
    for epoch in range(start_epoch, int(config["training"]["maximum_epochs"]) + 1):
        if epoch <= warmup_epochs:
            learning_rate = warmup_lr(
                epoch, warmup_epochs, float(config["training"]["learning_rate"]),
                float(config["training"]["warmup_start_fraction"]),
            )
            for group in optimiser.param_groups:
                group["lr"] = learning_rate
        train_result = train_epoch(model, loader, optimiser, class_weights, config, epoch, seed)
        validation_probability, validation_seconds = infer_database(
            model, validation_timelines, validation_database, statistics, config
        )
        validation_frame = common_grid_rows(
            validation_timelines, validation_database, validation_probability, fold, config
        )
        validation_score = participant_macro_f1(validation_frame)
        count_patience = epoch > warmup_epochs
        improved = stopping.update(validation_score, epoch, count_patience)
        before_lr = float(optimiser.param_groups[0]["lr"])
        if count_patience:
            scheduler.step(validation_score)
        after_lr = float(optimiser.param_groups[0]["lr"])
        if improved:
            save_checkpoint(
                best_checkpoint,
                {"epoch": epoch, "validation_participant_macro_f1": validation_score,
                 "model_state": model.state_dict()},
            )
        history.append(
            {
                "outer_fold": fold,
                "epoch": epoch,
                "phase": "warmup" if epoch <= warmup_epochs else "scheduled",
                "train_loss": train_result["loss"],
                "validation_participant_macro_f1": validation_score,
                "learning_rate_before_scheduler": before_lr,
                "learning_rate_after_scheduler": after_lr,
                "meaningful_improvement": improved,
                "bad_epochs": stopping.bad_epochs,
                "best_epoch": stopping.best_epoch,
                "best_validation_participant_macro_f1": stopping.best_score,
                "train_seconds": train_result["seconds"],
                "validation_seconds": validation_seconds,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        save_checkpoint(
            last_checkpoint,
            training_checkpoint(epoch, model, optimiser, scheduler, stopping),
        )
        print(
            f"[fold {fold} selection] epoch={epoch:03d} loss={train_result['loss']:.4f} "
            f"participant_f1={validation_score:.4f} lr={after_lr:.2e} "
            f"bad={stopping.bad_epochs}/{stopping.patience} "
            f"seconds={train_result['seconds'] + validation_seconds:.1f}",
            flush=True,
        )
        del validation_probability, validation_frame
        if count_patience and stopping.should_stop:
            stop_reason = "early_stopping"
            break
    if not best_checkpoint.exists():
        raise RuntimeError("No DSU-Net selection checkpoint was saved")
    locked = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    write_json(
        selection_directory / "selection_summary.json",
        {
            "status": "complete",
            "stop_reason": stop_reason,
            "epochs_completed": int(history[-1]["epoch"]),
            "best_epoch": int(locked["epoch"]),
            "best_validation_participant_macro_f1": float(locked["validation_participant_macro_f1"]),
            "outer_test_sensor_or_annotation_loaded": False,
        },
    )
    complete.write_text("PASS\n", encoding="utf-8")
    del model, optimiser, scheduler, loader
    gc.collect()
    torch.cuda.empty_cache()
    return split, development_timelines, development_database, statistics


def refit_and_test_fold(
    fold: int,
    config: dict[str, Any],
    output: Path,
    runtime: dict[str, Any],
) -> pd.DataFrame:
    fold_directory = output / f"outer_fold_{fold}"
    fold_directory.mkdir(parents=True, exist_ok=True)
    complete = fold_directory / "_COMPLETE"
    if complete.exists():
        return pd.read_csv(fold_directory / "oof_predictions.csv")
    fold_started = perf_counter()
    split, development_timelines, development_database, _ = selection_stage(
        fold, config, fold_directory, runtime
    )
    selection_summary = json.loads(
        (fold_directory / "selection" / "selection_summary.json").read_text(encoding="utf-8")
    )
    locked_epoch = int(selection_summary["best_epoch"])
    history = pd.read_csv(fold_directory / "selection" / "training_history.csv")
    selected_history = history.loc[history["epoch"] <= locked_epoch].sort_values("epoch")
    if selected_history["epoch"].tolist() != list(range(1, locked_epoch + 1)):
        raise AssertionError("Selection LR trajectory is incomplete")
    lr_trajectory = selected_history["learning_rate_before_scheduler"].astype(float).tolist()

    development_statistics = E10.training_statistics(
        development_timelines, float(config["training"]["class_weight_maximum"])
    )
    dataset = BlockDenseCentralChunkDataset(
        development_timelines,
        development_database,
        development_statistics["axis_mean"],
        development_statistics["axis_std"],
        int(config["data"]["chunk_samples"]),
        int(config["data"]["chunk_overlap_samples"]),
        int(config["training"]["supervision_margin_samples"]),
    )
    seed = int(config["training"]["seed"]) + fold * 1000 + 500_000
    set_seed(seed)
    loader = build_loader(
        dataset, int(config["training"]["batch_size"]), True,
        int(runtime["dataloader_workers"]), config, seed,
    )
    model = model_from_config(config).cuda()
    validate_geometry(model, config)
    optimiser = make_optimizer(model, config)
    class_weights = torch.tensor(
        development_statistics["class_weights"], dtype=torch.float32, device="cuda"
    )
    refit_history_path = fold_directory / "refit_history.csv"
    refit_history = pd.read_csv(refit_history_path).to_dict("records") if refit_history_path.exists() else []
    last_checkpoint = fold_directory / "refit_last_checkpoint.pt"
    start_epoch = 1
    if last_checkpoint.exists():
        start_epoch, _ = restore_checkpoint(last_checkpoint, model, optimiser)
    events = [
        {"event": "outer_development_loaded", "utc": utc_now(),
         "subjects": list(sorted(development_timelines)), "outer_test_loaded": False}
    ]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, locked_epoch + 1):
        learning_rate = float(lr_trajectory[epoch - 1])
        for group in optimiser.param_groups:
            group["lr"] = learning_rate
        result = train_epoch(model, loader, optimiser, class_weights, config, epoch, seed)
        refit_history.append(
            {"outer_fold": fold, "epoch": epoch, "locked_epoch": locked_epoch,
             "learning_rate": learning_rate, "train_loss": result["loss"],
             "train_seconds": result["seconds"], "outer_test_loaded": False}
        )
        pd.DataFrame(refit_history).to_csv(refit_history_path, index=False)
        save_checkpoint(last_checkpoint, training_checkpoint(epoch, model, optimiser))
        print(
            f"[fold {fold} refit] epoch={epoch:03d}/{locked_epoch:03d} "
            f"loss={result['loss']:.4f} lr={learning_rate:.2e} seconds={result['seconds']:.1f}",
            flush=True,
        )
    final_checkpoint = fold_directory / f"DSUNet_outerfold_{fold}_final.pt"
    save_checkpoint(
        final_checkpoint,
        {"epoch": locked_epoch, "model_state": model.state_dict(),
         "outer_development_subjects": tuple(sorted(development_timelines)),
         "sealed_outer_test_subjects": split.outer_test_subjects},
    )
    events.append({"event": "final_checkpoint_saved", "utc": utc_now(), "path": str(final_checkpoint)})

    _, test_annotation_path = annotation_paths(config, fold)
    events.append({"event": "sealed_test_annotation_opened", "utc": utc_now(), "path": str(test_annotation_path)})
    test_database = load_annotation(test_annotation_path, set(split.outer_test_subjects))
    events.append({"event": "sealed_test_sensor_opened", "utc": utc_now()})
    test_timelines, test_load_seconds = load_timelines(
        PROJECT_ROOT / str(config["data"]["timeline_h5"]), split.outer_test_subjects
    )
    test_probability, test_inference_seconds = infer_database(
        model, test_timelines, test_database, development_statistics, config
    )
    predictions = common_grid_rows(test_timelines, test_database, test_probability, fold, config)
    predictions.to_csv(fold_directory / "oof_predictions.csv", index=False)
    events.append({"event": "sealed_test_predictions_written", "utc": utc_now(), "rows": len(predictions)})
    write_json(fold_directory / "test_access_events.json", events)
    native = E10.native_subject_metrics(test_timelines, test_probability, fold)
    native.to_csv(fold_directory / "native_50hz_subject_metrics.csv", index=False)
    write_json(
        fold_directory / "refit_summary.json",
        {
            "outer_fold": fold,
            "status": "complete",
            "locked_epoch": locked_epoch,
            "selection_validation_participant_macro_f1": float(selection_summary["best_validation_participant_macro_f1"]),
            "full_outer_refit": True,
            "outer_development_subjects": len(development_timelines),
            "test_subjects": len(test_timelines),
            "test_predictions": len(predictions),
            "test_opened_after_final_checkpoint": True,
            "test_h5_load_seconds": test_load_seconds,
            "test_inference_seconds": test_inference_seconds,
            "trainable_parameters": trainable_parameters(model),
            "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
            "elapsed_seconds": perf_counter() - fold_started,
        },
    )
    complete.write_text("PASS\n", encoding="utf-8")
    del model, optimiser, loader, development_timelines, test_timelines, test_probability
    gc.collect()
    torch.cuda.empty_cache()
    return predictions


def subject_blocks(frame: pd.DataFrame) -> list[tuple[int, int]]:
    values = frame["block_id"].astype(str).to_numpy()
    starts = [0]
    for index in range(1, len(values)):
        if values[index] != values[index - 1]:
            starts.append(index)
    return list(zip(starts, starts[1:] + [len(values)]))


def participant_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subject, group in oof.groupby("subject_id", sort=True):
        group = group.sort_values(["block_id", "center_sample_50hz"]).reset_index(drop=True)
        truth = group["y_true"].to_numpy(dtype=np.int64)
        prediction = group["y_pred"].to_numpy(dtype=np.int64)
        labels = np.unique(truth)
        blocks = subject_blocks(group)
        true_segments = run_length_segments(truth, blocks)
        predicted_segments = run_length_segments(prediction, blocks)
        row: dict[str, Any] = {
            "subject_id": int(subject),
            "outer_fold": int(group["outer_fold"].iloc[0]),
            "n_predictions": len(group),
            "frame_macro_f1_present_classes": float(
                f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)
            ),
            "frame_balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "segment_edit_score": float(normalized_edit_score(true_segments, predicted_segments)),
        }
        for threshold in (0.10, 0.25, 0.50):
            _, _, _, score = segment_f1_counts(true_segments, predicted_segments, threshold)
            row[f"segment_f1_{int(threshold * 100)}"] = score
        for class_id, class_name in enumerate(CLASS_NAMES):
            row[f"support_{class_name}"] = int(np.sum(truth == class_id))
            row[f"f1_{class_name}"] = float(f1_score(truth == class_id, prediction == class_id, zero_division=0))
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean(values: np.ndarray, seed: int, replicates: int) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    draws = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "bootstrap_95ci_low": float(np.quantile(draws, 0.025)),
        "bootstrap_95ci_high": float(np.quantile(draws, 0.975)),
        "replicates": replicates,
    }


def aggregate(config: dict[str, Any], output: Path, folds: list[pd.DataFrame]) -> None:
    oof = pd.concat(folds, ignore_index=True).sort_values(
        ["subject_id", "block_id", "center_sample_50hz"]
    ).reset_index(drop=True)
    key = ["subject_id", "block_id", "center_sample_50hz"]
    if oof.duplicated(key).any() or oof["subject_id"].nunique() != 48:
        raise AssertionError("Invalid DSU-Net OOF coverage")
    oof_path = output / "dsunet_final_oof_predictions.csv"
    oof.to_csv(oof_path, index=False)
    reference = pd.read_csv(
        PROJECT_ROOT / str(config["data"]["final_reference_oof"]),
        usecols=key + ["outer_fold", "y_true"],
    )
    exact = oof.merge(reference, on=key, how="outer", suffixes=("_model", "_reference"), indicator=True)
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
    if any(grid[name] for name in ("model_only_rows", "reference_only_rows", "truth_mismatches", "fold_mismatches")):
        grid["status"] = "FAIL"
        raise AssertionError(f"Common-grid mismatch: {grid}")
    write_json(output / "common_grid_validation.json", grid)
    participants = participant_metrics(oof)
    participants.to_csv(output / "participant_metrics.csv", index=False)
    metrics = [
        "frame_macro_f1_present_classes", "frame_balanced_accuracy",
        "segment_f1_10", "segment_f1_25", "segment_f1_50", "segment_edit_score",
    ]
    replicates = int(config["evaluation"]["participant_bootstrap_replicates"])
    bootstrap = {
        metric: bootstrap_mean(participants[metric].to_numpy(), int(config["training"]["seed"]) + index, replicates)
        for index, metric in enumerate(metrics)
    }
    write_json(output / "participant_bootstrap_metrics.json", bootstrap)
    truth = oof["y_true"].to_numpy(dtype=np.int64)
    prediction = oof["y_pred"].to_numpy(dtype=np.int64)
    precision, recall, class_f1, support = precision_recall_fscore_support(
        truth, prediction, labels=range(5), zero_division=0
    )
    pd.DataFrame(
        {"class_id": range(5), "class_name": CLASS_NAMES, "precision": precision,
         "recall": recall, "f1": class_f1, "support": support}
    ).to_csv(output / "per_class_metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(truth, prediction, labels=range(5)), index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(output / "confusion_matrix.csv")
    purity_rows = []
    for stratum in config["evaluation"]["purity_strata"]:
        group = oof[oof["purity_stratum"] == stratum]
        purity_rows.append(
            {"purity_stratum": stratum, "n_predictions": len(group),
             "macro_f1_all_classes": float(f1_score(group["y_true"], group["y_pred"], labels=range(5), average="macro", zero_division=0)),
             "balanced_accuracy": float(balanced_accuracy_score(group["y_true"], group["y_pred"]))}
        )
    pd.DataFrame(purity_rows).to_csv(output / "purity_stratum_metrics.csv", index=False)
    native = pd.concat(
        [pd.read_csv(output / f"outer_fold_{fold}" / "native_50hz_subject_metrics.csv") for fold in range(5)],
        ignore_index=True,
    )
    native.to_csv(output / "native_50hz_subject_metrics.csv", index=False)
    fold_summaries = [json.loads((output / f"outer_fold_{fold}" / "refit_summary.json").read_text()) for fold in range(5)]
    summary = {
        "status": "PASS",
        "experiment": "29_dsunet_final_protocol_aligned",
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
        "native_50hz_frame_macro_f1_mean": float(native["native_frame_macro_f1_present_classes"].mean()),
        "native_50hz_segment_f1_10_mean": float(native["segment_f1_10"].mean()),
        "native_50hz_segment_f1_25_mean": float(native["segment_f1_25"].mean()),
        "native_50hz_segment_f1_50_mean": float(native["segment_f1_50"].mean()),
        "locked_epochs": [int(row["locked_epoch"]) for row in fold_summaries],
        "full_outer_refit": True,
        "raw_predictions_no_postprocessing": True,
        "test_access_protocol": "annotation and sensor timelines opened after final checkpoint",
        "wall_seconds_sum_folds": float(sum(row["elapsed_seconds"] for row in fold_summaries)),
        "oof_sha256": sha256_file(oof_path),
    }
    write_json(output / "experiment_summary.json", summary)
    (output / "_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def run_preflight(config: dict[str, Any], output: Path, runtime: dict[str, Any], batches: int) -> None:
    fold = 0
    split = load_frozen_timing_split(
        PROJECT_ROOT / str(config["data"]["outer_folds_csv"]),
        PROJECT_ROOT / str(config["data"]["inner_folds_csv"]),
        outer_test_fold=fold,
        inner_validation_fold=int(config["data"]["inner_validation_fold"]),
    )
    development_subjects = tuple(sorted(split.train_subjects + split.validation_subjects))
    timelines, _ = load_timelines(PROJECT_ROOT / str(config["data"]["timeline_h5"]), development_subjects)
    development_annotation_path, _ = annotation_paths(config, fold)
    database = load_annotation(development_annotation_path, set(development_subjects))
    training_timelines = {subject: timelines[subject] for subject in split.train_subjects}
    training_database = {block: record for block, record in database.items() if str(record["subject_id"]) in set(split.train_subjects)}
    statistics = E10.training_statistics(training_timelines, float(config["training"]["class_weight_maximum"]))
    dataset = BlockDenseCentralChunkDataset(
        training_timelines, training_database, statistics["axis_mean"], statistics["axis_std"],
        int(config["data"]["chunk_samples"]), int(config["data"]["chunk_overlap_samples"]),
        int(config["training"]["supervision_margin_samples"]),
    )
    loader = build_loader(dataset, int(config["training"]["batch_size"]), True, int(runtime["dataloader_workers"]), config, int(config["training"]["seed"]))
    model = model_from_config(config).cuda()
    validate_geometry(model, config)
    optimiser = make_optimizer(model, config)
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    result = train_epoch(model, loader, optimiser, weights, config, 1, int(config["training"]["seed"]), min(int(batches), len(loader)))
    model.eval()
    probe = torch.randn(1, 3, int(config["data"]["chunk_samples"]), device="cuda", requires_grad=True)
    model(probe)[0, :, probe.shape[-1] // 2].sum().backward()
    support = torch.nonzero(
        probe.grad.abs().sum(dim=(0, 1)) > 1e-12, as_tuple=False
    ).flatten().cpu().numpy()
    observed_span = int(support[-1] - support[0] + 1)
    payload = {
        "status": "PASS",
        "outer_test_sensor_or_annotation_loaded": False,
        "parameters": trainable_parameters(model),
        "training_chunks": len(dataset),
        "training_batches": len(loader),
        "measured_batches": result["batches"],
        "measured_train_seconds": result["seconds"],
        "projected_train_epoch_seconds": result["seconds"] / result["batches"] * len(loader),
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "analytical_receptive_field_samples": model.receptive_field,
        "analytical_temporal_radius_samples": model.temporal_radius,
        "observed_gradient_support_first": int(support[0]),
        "observed_gradient_support_last": int(support[-1]),
        "observed_gradient_support_span": observed_span,
        "groupnorm_layers": sum(isinstance(module, torch.nn.GroupNorm) for module in model.modules()),
        "dropout_layers": sum(isinstance(module, torch.nn.Dropout) for module in model.modules()),
        "batchnorm_layers": sum(isinstance(module, torch.nn.BatchNorm1d) for module in model.modules()),
        "chunk_samples": int(config["data"]["chunk_samples"]),
        "overlap_samples": int(config["data"]["chunk_overlap_samples"]),
        "supervision_margin_samples": int(config["training"]["supervision_margin_samples"]),
    }
    if observed_span > model.receptive_field:
        raise AssertionError(f"Observed support exceeds analytical bound: {payload}")
    write_json(output / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def main() -> None:
    global CLASS_NAMES
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    CLASS_NAMES = tuple(config.get("evaluation", {}).get("class_names", CLASS_NAMES))
    E10.CLASS_NAMES = CLASS_NAMES
    output = PROJECT_ROOT / str(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 29 requires CUDA")
    if os.environ.get("CONDA_DEFAULT_ENV") != "torch2":
        raise RuntimeError("Experiment 29 must run in the torch2 environment")
    runtime = configure_runtime(int(config["training"]["seed"]), int(config["compute"]["dataloader_workers"]))
    shutil.copy2(config_path, output / "config_snapshot.yaml")
    environment = {
        "created_utc": utc_now(), "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "sklearn": sklearn.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / (1024**2),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"), "runtime": runtime,
        "timeline_sha256": sha256_file(PROJECT_ROOT / str(config["data"]["timeline_h5"])),
        "outer_split_sha256": sha256_file(PROJECT_ROOT / str(config["data"]["outer_folds_csv"])),
        "inner_split_sha256": sha256_file(PROJECT_ROOT / str(config["data"]["inner_folds_csv"])),
        "config_sha256": sha256_file(config_path), "script_sha256": sha256_file(Path(__file__)),
    }
    write_json(output / "environment.json", environment)
    if args.preflight:
        run_preflight(config, output, runtime, args.preflight_batches)
        return
    folds_to_run = [args.outer_fold] if args.outer_fold is not None else list(range(5))
    for fold in folds_to_run:
        refit_and_test_fold(int(fold), config, output, runtime)
    if all((output / f"outer_fold_{fold}" / "_COMPLETE").exists() for fold in range(5)):
        folds = [pd.read_csv(output / f"outer_fold_{fold}" / "oof_predictions.csv") for fold in range(5)]
        aggregate(config, output, folds)


if __name__ == "__main__":
    main()
