"""Experiment 10: canonical dense acausal MS-TCN++ on continuous toddler HAR."""

from __future__ import annotations

import argparse
import hashlib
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
from toddler_ar.deep_models import BehaviorMSTCNPP, trainable_parameters  # noqa: E402
from toddler_ar.deep_training import (  # noqa: E402
    EarlyStoppingState,
    assign_purity_stratum,
    participant_metric_rows,
)

CLASS_NAMES = (
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mstcnpp_behavior.yaml",
    )
    parser.add_argument("--outer-fold", type=int, choices=range(5), default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-batches", type=int, default=24)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path, block_size: int = 1 << 20) -> str:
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
        "determinism": "best effort; warnings retained",
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "tf32": True,
    }


def chunk_starts(length: int, chunk: int, hop: int) -> list[int]:
    if length < chunk or chunk < 1 or hop < 1:
        raise ValueError("Invalid dense chunk geometry")
    starts = list(range(0, length - chunk + 1, hop))
    final = length - chunk
    if starts[-1] != final:
        starts.append(final)
    return starts


class DenseCentralChunkDataset(Dataset):
    """50%-overlap dense chunks supervised only in a context-valid center."""

    def __init__(
        self,
        timelines: dict[str, SubjectTimeline],
        mean: np.ndarray,
        standard_deviation: np.ndarray,
        chunk_samples: int,
        hop_samples: int,
        supervision_margin: int,
    ) -> None:
        self.timelines = timelines
        self.mean = np.asarray(mean, dtype=np.float32)
        self.standard_deviation = np.asarray(standard_deviation, dtype=np.float32)
        self.chunk_samples = int(chunk_samples)
        self.hop_samples = int(hop_samples)
        self.supervision_margin = int(supervision_margin)
        if 2 * self.supervision_margin >= self.chunk_samples:
            raise ValueError("Supervision margin leaves no dense center")
        self.index: list[tuple[str, int]] = []
        for subject, timeline in sorted(timelines.items()):
            for start in chunk_starts(
                len(timeline.behaviour), self.chunk_samples, self.hop_samples
            ):
                center = timeline.valid[
                    start + self.supervision_margin :
                    start + self.chunk_samples - self.supervision_margin
                ]
                if center.any():
                    self.index.append((subject, start))
        if not self.index:
            raise ValueError("No supervised dense chunks were generated")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        subject, start = self.index[index]
        timeline = self.timelines[subject]
        stop = start + self.chunk_samples
        acceleration = (
            (timeline.acceleration[start:stop] - self.mean)
            / self.standard_deviation
        ).T.copy()
        target = timeline.behaviour[start:stop].copy()
        target[~timeline.valid[start:stop]] = IGNORE_INDEX
        target[: self.supervision_margin] = IGNORE_INDEX
        target[-self.supervision_margin :] = IGNORE_INDEX
        return torch.from_numpy(acceleration), torch.from_numpy(target)


def training_statistics(
    timelines: dict[str, SubjectTimeline], class_weight_maximum: float
) -> dict[str, Any]:
    count = 0
    total = np.zeros(3, dtype=np.float64)
    square = np.zeros(3, dtype=np.float64)
    n_classes = len(CLASS_NAMES)
    class_counts = np.zeros(n_classes, dtype=np.int64)
    for timeline in timelines.values():
        values = timeline.acceleration[timeline.valid].astype(np.float64, copy=False)
        count += len(values)
        total += values.sum(axis=0)
        square += np.square(values).sum(axis=0)
        class_counts += np.bincount(
            timeline.behaviour[timeline.valid], minlength=n_classes
        )[:n_classes]
    if count < 2 or np.any(class_counts == 0):
        raise ValueError("Training subjects have insufficient valid class support")
    mean = total / count
    standard_deviation = np.sqrt(
        np.maximum(square / count - np.square(mean), 1e-12)
    )
    weights = np.sqrt(class_counts.sum() / (n_classes * class_counts.astype(np.float64)))
    weights /= weights.mean()
    maximum = float(class_weight_maximum)
    weights = np.clip(weights, 1.0 / maximum, maximum)
    weights /= weights.mean()
    return {
        "valid_training_samples": int(count),
        "axis_mean": mean.astype(np.float32),
        "axis_std": standard_deviation.astype(np.float32),
        "class_counts": class_counts,
        "class_weights": weights.astype(np.float32),
    }


def build_loader(
    dataset: Dataset,
    batch_size: int,
    workers: int,
    config: dict[str, Any],
    seed: int,
) -> DataLoader:
    compute = config["compute"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=bool(compute["pin_memory"]),
        persistent_workers=bool(compute["persistent_workers"]) and workers > 0,
        prefetch_factor=int(compute["prefetch_factor"]) if workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )


def model_from_config(config: dict[str, Any]) -> BehaviorMSTCNPP:
    values = dict(config["model"])
    values.pop("name")
    values.pop("role")
    return BehaviorMSTCNPP(**values)


def validate_geometry(model: BehaviorMSTCNPP, config: dict[str, Any]) -> None:
    data = config["data"]
    rationale = config["parameter_rationale"]
    chunk = int(data["chunk_samples"])
    overlap = int(data["chunk_overlap_samples"])
    emission = int(data["inference_emission_samples"])
    margin = int(config["training"]["supervision_margin_samples"])
    if overlap * 2 != chunk or emission != overlap:
        raise ValueError("Dense MS-TCN++ requires exact 50% overlap/emission")
    if margin < model.temporal_radius:
        raise ValueError("Emission margin is smaller than the model radius")
    if chunk - 2 * margin < emission:
        raise ValueError("Context-valid center does not cover the inference hop")
    if model.temporal_radius != int(rationale["temporal_radius_samples"]):
        raise ValueError("Configured and constructed temporal radii disagree")
    if model.receptive_field != int(rationale["receptive_field_samples"]):
        raise ValueError("Configured and constructed receptive fields disagree")


def dense_stage_loss(
    all_logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    smoothing_weight: float,
    smoothing_clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid_pairs = (target[:, 1:] != IGNORE_INDEX) & (
        target[:, :-1] != IGNORE_INDEX
    )
    classification_total = all_logits.sum() * 0.0
    smoothing_total = all_logits.sum() * 0.0
    for logits in all_logits:
        classification_total += F.cross_entropy(
            logits.float(), target, weight=class_weights, ignore_index=IGNORE_INDEX
        )
        if valid_pairs.any():
            log_probability = F.log_softmax(logits.float(), dim=1)
            difference = (
                log_probability[:, :, 1:]
                - log_probability.detach()[:, :, :-1]
            ).square().clamp(max=smoothing_clip)
            smoothing_total += difference.permute(0, 2, 1)[valid_pairs].mean()
    stages = all_logits.shape[0]
    classification = classification_total / stages
    smoothing = smoothing_total / stages
    return classification + smoothing_weight * smoothing, classification, smoothing


def train_epoch(
    model: BehaviorMSTCNPP,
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
    totals = np.zeros(3, dtype=np.float64)
    batches = 0
    training = config["training"]
    amp = bool(training["automatic_mixed_precision"])
    for acceleration, target in loader:
        acceleration = acceleration.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(acceleration)
            loss, classification, smoothing = dense_stage_loss(
                logits,
                target,
                class_weights,
                float(training["temporal_smoothing_weight"]),
                float(training["temporal_smoothing_clip"]),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training["gradient_clip_norm"])
        )
        optimiser.step()
        totals += (
            float(loss.detach()),
            float(classification.detach()),
            float(smoothing.detach()),
        )
        batches += 1
        if maximum_batches is not None and batches >= maximum_batches:
            break
    torch.cuda.synchronize()
    return {
        "loss": float(totals[0] / batches),
        "classification_loss": float(totals[1] / batches),
        "smoothing_loss": float(totals[2] / batches),
        "batches": batches,
        "seconds": perf_counter() - started,
    }


@torch.inference_mode()
def infer_timeline(
    model: BehaviorMSTCNPP,
    timeline: SubjectTimeline,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """Emit non-overlapping context-valid centers from 50%-overlap chunks."""

    model.eval()
    data = config["data"]
    training = config["training"]
    chunk = int(data["chunk_samples"])
    emission = int(data["inference_emission_samples"])
    margin = (chunk - emission) // 2
    values = (
        (timeline.acceleration - mean) / standard_deviation
    ).T.astype(np.float32, copy=False)
    sequence = torch.from_numpy(values)
    padded = F.pad(sequence, (margin, margin), mode="replicate")
    probabilities = np.empty((values.shape[1], 5), dtype=np.float32)
    starts = list(range(0, values.shape[1], emission))
    batch_size = int(training["inference_batch_size"])
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        chunks: list[torch.Tensor] = []
        valid_lengths: list[int] = []
        for start in batch_starts:
            valid_length = min(emission, values.shape[1] - start)
            candidate = padded[:, start : start + chunk]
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
            logits = model(acceleration)[-1, :, :, margin : margin + emission]
        batch_probability = (
            torch.softmax(logits.float(), dim=1).permute(0, 2, 1).cpu().numpy()
        )
        for index, (start, valid_length) in enumerate(
            zip(batch_starts, valid_lengths)
        ):
            probabilities[start : start + valid_length] = batch_probability[
                index, :valid_length
            ]
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-4):
        raise RuntimeError("Dense probabilities are not normalized")
    return probabilities


def common_grid_rows(
    timelines: dict[str, SubjectTimeline],
    probabilities: dict[str, np.ndarray],
    outer_fold: int,
    config: dict[str, Any],
) -> pd.DataFrame:
    data = config["data"]
    sampling_hz = float(data["sampling_hz"])
    hop = int(round(float(data["common_prediction_grid_seconds"]) * sampling_hz))
    edge = int(round(float(data["common_edge_support_seconds"]) * sampling_hz))
    purity_half = int(
        round(float(config["evaluation"]["purity_reference_seconds"]) * sampling_hz / 2)
    )
    rows: list[dict[str, Any]] = []
    for subject, timeline in sorted(timelines.items()):
        for center in range(edge, len(timeline.behaviour) - edge, hop):
            if not timeline.valid[center]:
                continue
            truth = int(timeline.behaviour[center])
            probability = probabilities[subject][center]
            local = timeline.behaviour[center - purity_half : center + purity_half]
            purity = float(np.mean(local == truth))
            row: dict[str, Any] = {
                "subject_id": subject,
                "timestamp_seconds": center / sampling_hz,
                "center_sample_50hz": center,
                "outer_fold": outer_fold,
                "y_true": truth,
                "y_pred": int(np.argmax(probability)),
                "transient_true": int(timeline.transient[center]),
                "window_purity": purity,
            }
            for class_id in range(len(CLASS_NAMES)):
                row[f"prob_class_{class_id}"] = float(probability[class_id])
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["purity_stratum"] = assign_purity_stratum(
        frame["window_purity"].to_numpy()
    )
    return frame


def participant_common_macro_f1(frame: pd.DataFrame) -> float:
    scores = []
    for _, group in frame.groupby("subject_id"):
        present = np.unique(group["y_true"])
        scores.append(
            f1_score(
                group["y_true"],
                group["y_pred"],
                labels=present,
                average="macro",
                zero_division=0,
            )
        )
    return float(np.mean(scores))


def segments(values: np.ndarray, valid: np.ndarray) -> list[tuple[int, int, int]]:
    output: list[tuple[int, int, int]] = []
    start: int | None = None
    label = IGNORE_INDEX
    for index in range(len(values) + 1):
        is_valid = index < len(values) and bool(valid[index])
        value = int(values[index]) if is_valid else IGNORE_INDEX
        if start is not None and (not is_valid or value != label):
            output.append((label, start, index))
            start = None
        if is_valid and start is None:
            start, label = index, value
    return output


def segment_f1_counts(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    threshold: float,
) -> tuple[int, int, int, float]:
    true_segments = segments(truth, valid)
    predicted_segments = segments(prediction, valid)
    used: set[int] = set()
    true_positive = 0
    false_positive = 0
    for predicted_label, predicted_start, predicted_stop in predicted_segments:
        best_iou = 0.0
        best_index = -1
        for index, (true_label, true_start, true_stop) in enumerate(true_segments):
            if index in used or true_label != predicted_label:
                continue
            intersection = max(
                0, min(predicted_stop, true_stop) - max(predicted_start, true_start)
            )
            union = max(predicted_stop, true_stop) - min(predicted_start, true_start)
            iou = intersection / union if union else 0.0
            if iou > best_iou:
                best_iou, best_index = iou, index
        if best_iou >= threshold:
            true_positive += 1
            used.add(best_index)
        else:
            false_positive += 1
    false_negative = len(true_segments) - len(used)
    denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / denominator if denominator else 0.0
    return true_positive, false_positive, false_negative, float(f1)


def native_subject_metrics(
    timelines: dict[str, SubjectTimeline],
    probabilities: dict[str, np.ndarray],
    outer_fold: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subject, timeline in sorted(timelines.items()):
        probability = probabilities[subject]
        prediction = probability.argmax(axis=1)
        valid = timeline.valid
        present = np.unique(timeline.behaviour[valid])
        true_segments = len(segments(timeline.behaviour, valid))
        predicted_segments = len(segments(prediction, valid))
        row: dict[str, Any] = {
            "subject_id": subject,
            "outer_fold": outer_fold,
            "valid_frames": int(valid.sum()),
            "native_frame_macro_f1_present_classes": f1_score(
                timeline.behaviour[valid],
                prediction[valid],
                labels=present,
                average="macro",
                zero_division=0,
            ),
            "native_balanced_accuracy": balanced_accuracy_score(
                timeline.behaviour[valid], prediction[valid]
            ),
            "true_segment_count": true_segments,
            "predicted_segment_count": predicted_segments,
            "fragmentation_ratio": predicted_segments / max(true_segments, 1),
        }
        for threshold in (0.10, 0.25, 0.50):
            tp, fp, fn, score = segment_f1_counts(
                timeline.behaviour, prediction, valid, threshold
            )
            suffix = int(threshold * 100)
            row[f"segment_f1_{suffix}"] = score
            row[f"segment_tp_{suffix}"] = tp
            row[f"segment_fp_{suffix}"] = fp
            row[f"segment_fn_{suffix}"] = fn
        rows.append(row)
    return pd.DataFrame(rows)


def infer_subjects(
    model: BehaviorMSTCNPP,
    timelines: dict[str, SubjectTimeline],
    statistics: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], float]:
    started = perf_counter()
    output = {
        subject: infer_timeline(
            model,
            timeline,
            statistics["axis_mean"],
            statistics["axis_std"],
            config,
        )
        for subject, timeline in sorted(timelines.items())
    }
    torch.cuda.synchronize()
    return output, perf_counter() - started


def warmup_lr(epoch: int, epochs: int, base: float, start: float) -> float:
    if epochs <= 1:
        return base
    progress = (epoch - 1) / (epochs - 1)
    return base * (start + (1.0 - start) * progress)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def checkpoint_payload(
    epoch: int,
    model: BehaviorMSTCNPP,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    stopping: EarlyStoppingState,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimiser_state": optimiser.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "early_stopping": asdict(stopping),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def restore_checkpoint(
    path: Path,
    model: BehaviorMSTCNPP,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
) -> tuple[int, EarlyStoppingState]:
    checkpoint = torch.load(path, map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimiser.load_state_dict(checkpoint["optimiser_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    torch.cuda.set_rng_state_all(
        [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
    )
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    return int(checkpoint["epoch"]) + 1, EarlyStoppingState(
        **checkpoint["early_stopping"]
    )


def split_and_development_data(
    outer_fold: int, config: dict[str, Any]
) -> tuple[Any, dict[str, SubjectTimeline], dict[str, SubjectTimeline], float]:
    data = config["data"]
    split = load_frozen_timing_split(
        PROJECT_ROOT / str(data["outer_folds_csv"]),
        PROJECT_ROOT / str(data["inner_folds_csv"]),
        outer_test_fold=outer_fold,
        inner_validation_fold=int(data["inner_validation_fold"]),
    )
    subjects = tuple(sorted(split.train_subjects + split.validation_subjects))
    timelines, load_seconds = load_timelines(
        PROJECT_ROOT / str(data["timeline_h5"]), subjects
    )
    if set(timelines) & set(split.outer_test_subjects):
        raise RuntimeError("Outer-test data loaded before checkpoint lock")
    training = {subject: timelines[subject] for subject in split.train_subjects}
    validation = {subject: timelines[subject] for subject in split.validation_subjects}
    return split, training, validation, load_seconds


def run_preflight(
    config: dict[str, Any], output_directory: Path, runtime: dict[str, Any], batches: int
) -> None:
    torch.cuda.reset_peak_memory_stats()
    split, training_timelines, validation_timelines, load_seconds = (
        split_and_development_data(0, config)
    )
    training = config["training"]
    data = config["data"]
    statistics = training_statistics(
        training_timelines, float(training["class_weight_maximum"])
    )
    dataset = DenseCentralChunkDataset(
        training_timelines,
        statistics["axis_mean"],
        statistics["axis_std"],
        int(data["chunk_samples"]),
        int(data["chunk_overlap_samples"]),
        int(training["supervision_margin_samples"]),
    )
    loader = build_loader(
        dataset,
        int(training["batch_size"]),
        int(runtime["dataloader_workers"]),
        config,
        int(training["seed"]),
    )
    model = model_from_config(config).cuda()
    validate_geometry(model, config)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    class_weights = torch.tensor(
        statistics["class_weights"], dtype=torch.float32, device="cuda"
    )
    result = train_epoch(
        model,
        loader,
        optimiser,
        class_weights,
        config,
        epoch=1,
        seed=int(training["seed"]),
        maximum_batches=min(int(batches), len(loader)),
    )
    validation_subject = sorted(validation_timelines)[0]
    started = perf_counter()
    probability = infer_timeline(
        model,
        validation_timelines[validation_subject],
        statistics["axis_mean"],
        statistics["axis_std"],
        config,
    )
    torch.cuda.synchronize()
    validation_seconds = perf_counter() - started
    subject_samples = len(validation_timelines[validation_subject].behaviour)
    total_validation_samples = sum(
        len(timeline.behaviour) for timeline in validation_timelines.values()
    )
    estimated_train = result["seconds"] / result["batches"] * len(loader)
    estimated_validation = validation_seconds / subject_samples * total_validation_samples
    payload = {
        "status": "PASS",
        "outer_fold": 0,
        "outer_test_subjects_loaded": [],
        "training_subjects": len(split.train_subjects),
        "validation_subjects": len(split.validation_subjects),
        "h5_load_seconds": load_seconds,
        "training_chunks": len(dataset),
        "training_batches": len(loader),
        "measured_training_batches": result["batches"],
        "measured_training_seconds": result["seconds"],
        "measured_validation_subject": validation_subject,
        "measured_validation_seconds": validation_seconds,
        "estimated_epoch_seconds": estimated_train + estimated_validation,
        "estimated_train_seconds": estimated_train,
        "estimated_validation_seconds": estimated_validation,
        "parameters": trainable_parameters(model),
        "temporal_radius_samples": model.temporal_radius,
        "receptive_field_samples": model.receptive_field,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "probability_shape": list(probability.shape),
        "probability_sum_max_error": float(
            np.max(np.abs(probability.sum(axis=1) - 1.0))
        ),
    }
    (output_directory / "preflight.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)


def run_fold(
    outer_fold: int,
    config: dict[str, Any],
    output_directory: Path,
    runtime: dict[str, Any],
) -> None:
    fold_directory = output_directory / f"outer_fold_{outer_fold}"
    complete_path = fold_directory / "_COMPLETE"
    if complete_path.exists():
        print(f"[resume] outer fold {outer_fold} already complete", flush=True)
        return
    fold_directory.mkdir(parents=True, exist_ok=True)
    fold_started = perf_counter()
    started_utc = utc_now()
    training = config["training"]
    data = config["data"]
    seed = int(training["seed"]) + outer_fold * 1000
    set_seed(seed)
    split, training_timelines, validation_timelines, load_seconds = (
        split_and_development_data(outer_fold, config)
    )
    split_payload = asdict(split)
    split_payload["outer_test_loaded_before_checkpoint_lock"] = False
    (fold_directory / "subject_split.json").write_text(
        json.dumps(split_payload, indent=2), encoding="utf-8"
    )
    statistics = training_statistics(
        training_timelines, float(training["class_weight_maximum"])
    )
    dataset = DenseCentralChunkDataset(
        training_timelines,
        statistics["axis_mean"],
        statistics["axis_std"],
        int(data["chunk_samples"]),
        int(data["chunk_overlap_samples"]),
        int(training["supervision_margin_samples"]),
    )
    preparation = {
        "h5_load_seconds": load_seconds,
        "training_subjects": len(training_timelines),
        "validation_subjects": len(validation_timelines),
        "valid_training_samples": statistics["valid_training_samples"],
        "axis_mean": statistics["axis_mean"].tolist(),
        "axis_std": statistics["axis_std"].tolist(),
        "class_counts": statistics["class_counts"].tolist(),
        "class_weights": statistics["class_weights"].tolist(),
        "training_chunks": len(dataset),
        "chunk_samples": int(data["chunk_samples"]),
        "chunk_overlap_samples": int(data["chunk_overlap_samples"]),
        "supervision_margin_samples": int(training["supervision_margin_samples"]),
        "outer_test_subjects_loaded": [],
    }
    (fold_directory / "preparation_summary.json").write_text(
        json.dumps(preparation, indent=2), encoding="utf-8"
    )
    loader = build_loader(
        dataset,
        int(training["batch_size"]),
        int(runtime["dataloader_workers"]),
        config,
        seed,
    )
    model = model_from_config(config).cuda()
    validate_geometry(model, config)
    torch.cuda.reset_peak_memory_stats()
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="max",
        factor=float(training["scheduler_factor"]),
        patience=int(training["scheduler_patience"]),
        threshold=float(training["meaningful_macro_f1_delta"]),
        threshold_mode="abs",
        min_lr=float(training["minimum_learning_rate"]),
    )
    class_weights = torch.tensor(
        statistics["class_weights"], dtype=torch.float32, device="cuda"
    )
    stopping = EarlyStoppingState(
        patience=int(training["early_stopping_patience"]),
        min_delta=float(training["meaningful_macro_f1_delta"]),
    )
    history_path = fold_directory / "training_history.csv"
    last_checkpoint = fold_directory / "last_checkpoint.pt"
    best_checkpoint = fold_directory / "best_checkpoint.pt"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    start_epoch = 1
    if last_checkpoint.exists():
        start_epoch, stopping = restore_checkpoint(
            last_checkpoint, model, optimiser, scheduler
        )
        print(f"[fold {outer_fold}] resuming at epoch {start_epoch}", flush=True)
    warmup_epochs = int(training["warmup_epochs"])
    stop_reason = "maximum_epochs"
    for epoch in range(start_epoch, int(training["maximum_epochs"]) + 1):
        if epoch <= warmup_epochs:
            learning_rate = warmup_lr(
                epoch,
                warmup_epochs,
                float(training["learning_rate"]),
                float(training["warmup_start_fraction"]),
            )
            for group in optimiser.param_groups:
                group["lr"] = learning_rate
        train_result = train_epoch(
            model, loader, optimiser, class_weights, config, epoch, seed
        )
        validation_probability, validation_seconds = infer_subjects(
            model, validation_timelines, statistics, config
        )
        validation_frame = common_grid_rows(
            validation_timelines, validation_probability, outer_fold, config
        )
        validation_score = participant_common_macro_f1(validation_frame)
        count_patience = epoch > warmup_epochs
        improved = stopping.update(validation_score, epoch, count_patience)
        before_lr = float(optimiser.param_groups[0]["lr"])
        if count_patience:
            scheduler.step(validation_score)
        after_lr = float(optimiser.param_groups[0]["lr"])
        if improved:
            save_checkpoint(
                best_checkpoint,
                {
                    "epoch": epoch,
                    "validation_participant_macro_f1": validation_score,
                    "model_state": model.state_dict(),
                },
            )
        history.append(
            {
                "outer_fold": outer_fold,
                "epoch": epoch,
                "phase": "warmup" if epoch <= warmup_epochs else "scheduled",
                "train_loss": train_result["loss"],
                "train_classification_loss": train_result["classification_loss"],
                "train_smoothing_loss": train_result["smoothing_loss"],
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
            checkpoint_payload(epoch, model, optimiser, scheduler, stopping),
        )
        print(
            f"[fold {outer_fold}] epoch={epoch:03d} train={train_result['loss']:.4f} "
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
        raise RuntimeError("No best dense MS-TCN++ checkpoint was saved")
    locked = torch.load(best_checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(locked["model_state"])
    test_timelines, test_load_seconds = load_timelines(
        PROJECT_ROOT / str(data["timeline_h5"]), split.outer_test_subjects
    )
    test_probability, test_seconds = infer_subjects(
        model, test_timelines, statistics, config
    )
    prediction = common_grid_rows(
        test_timelines, test_probability, outer_fold, config
    )
    prediction.to_csv(fold_directory / "oof_predictions.csv", index=False)
    participant = pd.DataFrame(
        participant_metric_rows(
            prediction["subject_id"].astype(str).to_numpy(),
            prediction["y_true"].to_numpy(),
            prediction["y_pred"].to_numpy(),
            prediction["outer_fold"].to_numpy(),
            CLASS_NAMES,
        )
    )
    participant.to_csv(fold_directory / "participant_metrics.csv", index=False)
    native = native_subject_metrics(test_timelines, test_probability, outer_fold)
    native.to_csv(fold_directory / "native_50hz_subject_metrics.csv", index=False)
    native_directory = fold_directory / "native_predictions"
    native_directory.mkdir(exist_ok=True)
    for subject, probability in test_probability.items():
        timeline = test_timelines[subject]
        np.savez_compressed(
            native_directory / f"subject_{subject}.npz",
            probability=probability.astype(np.float16),
            y_true=timeline.behaviour.astype(np.int8),
            valid=timeline.valid,
            transient=timeline.transient.astype(np.int8),
        )
    fold_summary = {
        "outer_fold": outer_fold,
        "status": "complete",
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "wall_clock_seconds": perf_counter() - fold_started,
        "stop_reason": stop_reason,
        "epochs_completed": int(history[-1]["epoch"]),
        "best_epoch": int(locked["epoch"]),
        "best_validation_participant_macro_f1": float(
            locked["validation_participant_macro_f1"]
        ),
        "test_inference_seconds": test_seconds,
        "test_h5_load_seconds": test_load_seconds,
        "test_subjects": len(split.outer_test_subjects),
        "common_grid_test_predictions": len(prediction),
        "test_used_once_after_checkpoint_lock": True,
        "participant_macro_f1_mean": float(
            participant["behavior_macro_f1_present_classes"].mean()
        ),
        "native_segment_f1_25_mean": float(native["segment_f1_25"].mean()),
        "native_fragmentation_ratio_mean": float(native["fragmentation_ratio"].mean()),
        "trainable_parameters": trainable_parameters(model),
        "temporal_radius_samples": model.temporal_radius,
        "receptive_field_samples": model.receptive_field,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    (fold_directory / "fold_summary.json").write_text(
        json.dumps(fold_summary, indent=2), encoding="utf-8"
    )
    complete_path.write_text(utc_now(), encoding="utf-8")
    del model, optimiser, loader, test_probability, test_timelines
    torch.cuda.empty_cache()


def bootstrap_mean(values: np.ndarray, replicates: int, seed: int) -> dict[str, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(replicates, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "iqr_low": float(np.quantile(values, 0.25)),
        "iqr_high": float(np.quantile(values, 0.75)),
        "bootstrap_95ci_low": float(low),
        "bootstrap_95ci_high": float(high),
    }


def aggregate(config: dict[str, Any], output_directory: Path) -> None:
    fold_paths = [output_directory / f"outer_fold_{fold}" for fold in range(5)]
    if not all((path / "_COMPLETE").exists() for path in fold_paths):
        print("Not all dense MS-TCN++ folds are complete; aggregation deferred.", flush=True)
        return
    predictions = pd.concat(
        [pd.read_csv(path / "oof_predictions.csv") for path in fold_paths],
        ignore_index=True,
    ).sort_values(["subject_id", "timestamp_seconds"])
    if predictions["subject_id"].nunique() != 48:
        raise AssertionError("OOF predictions do not cover 48 subjects")
    if predictions.duplicated(["subject_id", "timestamp_seconds"]).any():
        raise AssertionError("Duplicate OOF subject-timestamps detected")
    predictions.to_csv(output_directory / "mstcnpp_oof_predictions.csv", index=False)
    participant = pd.DataFrame(
        participant_metric_rows(
            predictions["subject_id"].astype(str).to_numpy(),
            predictions["y_true"].to_numpy(),
            predictions["y_pred"].to_numpy(),
            predictions["outer_fold"].to_numpy(),
            CLASS_NAMES,
        )
    )
    participant.to_csv(output_directory / "participant_metrics.csv", index=False)
    native = pd.concat(
        [pd.read_csv(path / "native_50hz_subject_metrics.csv") for path in fold_paths],
        ignore_index=True,
    )
    native.to_csv(output_directory / "native_50hz_subject_metrics.csv", index=False)
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions["y_true"], predictions["y_pred"], labels=np.arange(5), zero_division=0
    )
    pd.DataFrame(
        {
            "class_id": np.arange(5),
            "class_name": CLASS_NAMES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    ).to_csv(output_directory / "pooled_per_class_metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=np.arange(5)),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(output_directory / "pooled_confusion_matrix.csv")
    purity_rows = []
    for stratum in config["evaluation"]["purity_strata"]:
        group = predictions[predictions["purity_stratum"] == stratum]
        scores = []
        for _, subject_group in group.groupby("subject_id"):
            present = np.unique(subject_group["y_true"])
            scores.append(
                f1_score(
                    subject_group["y_true"],
                    subject_group["y_pred"],
                    labels=present,
                    average="macro",
                    zero_division=0,
                )
            )
        purity_rows.append(
            {
                "purity_stratum": stratum,
                "predictions": len(group),
                "subjects": group["subject_id"].nunique(),
                "participant_macro_f1_mean": float(np.mean(scores)) if scores else np.nan,
                "diagnostic_only": True,
            }
        )
    pd.DataFrame(purity_rows).to_csv(
        output_directory / "purity_stratified_metrics.csv", index=False
    )
    fold_summaries = [
        json.loads((path / "fold_summary.json").read_text(encoding="utf-8"))
        for path in fold_paths
    ]
    values = participant["behavior_macro_f1_present_classes"].to_numpy()
    summary = {
        "experiment": "10_canonical_dense_acausal_mstcnpp_behavior",
        "status": "PASS",
        "completed_utc": utc_now(),
        "model": "canonical dense acausal behavior-only MS-TCN++",
        "outer_protocol": "frozen constrained duration-aware five-fold subject CV",
        "subjects": 48,
        "common_grid_oof_predictions": len(predictions),
        "participant_macro_f1": bootstrap_mean(
            values,
            int(config["evaluation"]["participant_bootstrap_replicates"]),
            int(config["training"]["seed"]),
        ),
        "native_50hz_frame_macro_f1_mean": float(
            native["native_frame_macro_f1_present_classes"].mean()
        ),
        "native_50hz_segment_f1_10_mean": float(native["segment_f1_10"].mean()),
        "native_50hz_segment_f1_25_mean": float(native["segment_f1_25"].mean()),
        "native_50hz_segment_f1_50_mean": float(native["segment_f1_50"].mean()),
        "native_fragmentation_ratio_mean": float(native["fragmentation_ratio"].mean()),
        "best_epochs": [row["best_epoch"] for row in fold_summaries],
        "epochs_completed": [row["epochs_completed"] for row in fold_summaries],
        "stop_reasons": [row["stop_reason"] for row in fold_summaries],
        "acausal_past_future_context": True,
        "raw_predictions_no_postprocessing": True,
        "purity_used_for_training_or_selection": False,
        "test_use": "once per fold after validation checkpoint lock",
        "gpu": torch.cuda.get_device_name(0),
        "cpu_threads": os.cpu_count() or 1,
    }
    (output_directory / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_directory / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_directory = PROJECT_ROOT / str(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 10 requires the approved CUDA GPU")
    if os.environ.get("CONDA_DEFAULT_ENV") != "torch2":
        raise RuntimeError("Experiment 10 must run in the torch2 environment")
    runtime = configure_runtime(
        int(config["training"]["seed"]),
        int(config["compute"]["dataloader_workers"]),
    )
    shutil.copy2(config_path, output_directory / "config_snapshot.yaml")
    timeline_path = PROJECT_ROOT / str(config["data"]["timeline_h5"])
    outer_path = PROJECT_ROOT / str(config["data"]["outer_folds_csv"])
    inner_path = PROJECT_ROOT / str(config["data"]["inner_folds_csv"])
    environment = {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "sklearn": sklearn.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / (1024**2),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "runtime": runtime,
        "timeline_sha256": sha256(timeline_path),
        "outer_split_sha256": sha256(outer_path),
        "inner_split_sha256": sha256(inner_path),
        "config_sha256": sha256(config_path),
        "script_sha256": sha256(Path(__file__)),
    }
    (output_directory / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    if args.preflight:
        run_preflight(config, output_directory, runtime, args.preflight_batches)
        return
    folds = [args.outer_fold] if args.outer_fold is not None else list(range(5))
    for outer_fold in folds:
        run_fold(int(outer_fold), config, output_directory, runtime)
    aggregate(config, output_directory)


if __name__ == "__main__":
    main()
