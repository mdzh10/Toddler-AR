"""Experiment 37: matched fold-0 MonoSelfPAB transfer screen.

Train the official-pretrained encoder and an architecture-matched random
initialisation control on the same subject-exclusive fold-0 development data.
The outer-test subject arrays are never opened.  Validation predictions from
overlapping 60-second chunks are probability-averaged before evaluation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import types
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "37_monoselfpab_matched_onefold_screen"
AUDIT = PROJECT / "36_monoselfpab_compatibility_audit"
UPSTREAM = AUDIT / "upstream" / "SelfPAB"
CHECKPOINT = UPSTREAM / "params" / "MonoSelfPAB_upstream" / "upstream_model.ckpt"
NORM = (
    UPSTREAM
    / "params"
    / "norm_params"
    / "HUNT4_B"
    / "normalization_params_STFT_feats78_seqlen599"
)
TIMELINE = PROJECT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
SPLIT = (
    PROJECT
    / "15_harnet5_finetuned_50hz"
    / "pretrained_finetune"
    / "outer_fold_0"
    / "subject_split.json"
)

sys.path.insert(0, str(PROJECT / "src"))
from toddler_ar.deep_training import EarlyStoppingState, participant_macro_f1  # noqa: E402
from toddler_ar.monoselfpab import (  # noqa: E402
    MonoSelfPABEncoder,
    MonoSelfPABToddlerClassifier,
    ToddlerTokenHead,
    build_pretrained_encoder,
)
from toddler_ar.sequence_evaluation import (  # noqa: E402
    boundary_events,
    boundary_f1_counts,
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
SEED = 20260812
CONTEXT_TOKENS = 119
STRIDE_TOKENS = 60
BATCH_SIZE = 32
MAX_EPOCHS = 300
WARMUP_EPOCHS = 5
ENCODER_LR = 3e-5
HEAD_LR = 3e-4
WEIGHT_DECAY = 0.01
SCHEDULER_PATIENCE = 10
EARLY_STOPPING_PATIENCE = 35
MIN_DELTA = 0.001
CLASS_WEIGHTS = np.asarray(
    [
        2.0448498618887445,
        0.5327435316650146,
        0.4851424918740759,
        1.1380547924485107,
        0.7992093221236541,
    ],
    dtype=np.float32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-name",
        default="37_monoselfpab_matched_onefold_screen",
        help="Root-level experiment output folder name",
    )
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument(
        "--experiment-name", default="37_monoselfpab_matched_onefold_screen"
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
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


def configure_runtime() -> dict[str, Any]:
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
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 37 requires the configured CUDA GPU")
    return {
        "logical_cpu_cores": cpu_count,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def locked_centers(start: int, stop: int) -> np.ndarray:
    first = int(math.ceil((start + 25) / 25) * 25)
    last = int(math.floor((stop - 25) / 25) * 25)
    if last < first:
        return np.empty(0, dtype=np.int64)
    return np.arange(first, last + 1, 25, dtype=np.int64)


def official_stft(raw_xyz: np.ndarray) -> np.ndarray:
    values = torch.from_numpy(np.ascontiguousarray(raw_xyz, dtype=np.float32))
    spectrum = torch.stft(
        values.T.contiguous(),
        n_fft=50,
        hop_length=25,
        win_length=50,
        window=torch.hann_window(50),
        center=False,
        return_complex=True,
    ).abs()
    return spectrum.permute(2, 0, 1).reshape(spectrum.shape[-1], 78).numpy()


def chunk_starts(length: int) -> list[int]:
    if length <= CONTEXT_TOKENS:
        return [0]
    starts = list(range(0, length - CONTEXT_TOKENS + 1, STRIDE_TOKENS))
    tail = length - CONTEXT_TOKENS
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def build_development_cache(
    train_subjects: list[str], validation_subjects: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mean = np.loadtxt(NORM / "mean.csv").astype(np.float32)
    std = np.loadtxt(NORM / "std.csv").astype(np.float32)
    if mean.shape != (78,) or std.shape != (78,) or np.any(std <= 0):
        raise RuntimeError("Invalid official HUNT4_B normalization parameters")
    allowed = set(train_subjects) | set(validation_subjects)
    records: list[dict[str, Any]] = []
    with h5py.File(TIMELINE, "r") as h5:
        available = set(h5["W1"].keys())
        if not allowed <= available:
            raise RuntimeError("A development subject is missing from the timeline")
        for subject in sorted(allowed, key=int):
            group = h5["W1"][subject]
            valid = group["valid_mask"][:].astype(bool)
            labels = group["y_behavior"][:].astype(np.int64)
            evaluable = valid & (labels >= 0) & (labels < len(CLASS_NAMES))
            for block_index, (start, stop) in enumerate(true_runs(evaluable)):
                centers = locked_centers(int(start), int(stop))
                if not len(centers):
                    continue
                raw_start = int(centers[0] - 25)
                raw_stop = int(centers[-1] + 25)
                raw = np.asarray(
                    group["X_raw"][raw_start:raw_stop], dtype=np.float32
                )
                features = (official_stft(raw) - mean) / std
                if len(features) != len(centers):
                    raise AssertionError("STFT/locked-grid alignment failure")
                common_harnet5 = (centers - start >= 125) & (stop - centers >= 125)
                records.append(
                    {
                        "subject_id": subject,
                        "partition": (
                            "train" if subject in set(train_subjects) else "validation"
                        ),
                        "block_index": int(block_index),
                        "source_start": int(start),
                        "source_stop": int(stop),
                        "centers": centers,
                        "features": np.ascontiguousarray(features, dtype=np.float32),
                        "labels": labels[centers].astype(np.int64),
                        "common_harnet5": common_harnet5,
                    }
                )
    manifest_rows = []
    for index, record in enumerate(records):
        manifest_rows.append(
            {
                "record_index": index,
                "subject_id": record["subject_id"],
                "partition": record["partition"],
                "block_index": record["block_index"],
                "source_start": record["source_start"],
                "source_stop": record["source_stop"],
                "tokens": len(record["labels"]),
                "common_harnet5_tokens": int(record["common_harnet5"].sum()),
                "chunks": len(chunk_starts(len(record["labels"]))),
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(OUTPUT / "development_block_manifest.csv", index=False)
    summary = {
        "records": len(records),
        "train_records": int((manifest["partition"] == "train").sum()),
        "validation_records": int((manifest["partition"] == "validation").sum()),
        "train_tokens": int(manifest.query("partition == 'train'")["tokens"].sum()),
        "validation_tokens": int(
            manifest.query("partition == 'validation'")["tokens"].sum()
        ),
        "validation_common_harnet5_tokens": int(
            manifest.query("partition == 'validation'")["common_harnet5_tokens"].sum()
        ),
        "train_chunks": int(
            manifest.query("partition == 'train'")["chunks"].sum()
        ),
        "validation_chunks": int(
            manifest.query("partition == 'validation'")["chunks"].sum()
        ),
        "outer_test_sensor_arrays_opened": False,
    }
    return records, summary


class ChunkDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], partition: str) -> None:
        self.records = records
        self.index: list[tuple[int, int, int]] = []
        self.coverage: dict[int, np.ndarray] = {}
        for record_index, record in enumerate(records):
            if record["partition"] != partition:
                continue
            length = len(record["labels"])
            coverage = np.zeros(length, dtype=np.float32)
            starts = chunk_starts(length)
            for start in starts:
                stop = min(start + CONTEXT_TOKENS, length)
                coverage[start:stop] += 1.0
                self.index.append((record_index, start, stop - start))
            if np.any(coverage == 0):
                raise AssertionError("Chunking left uncovered tokens")
            self.coverage[record_index] = coverage

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        record_index, start, length = self.index[item]
        record = self.records[record_index]
        features = np.zeros((CONTEXT_TOKENS, 78), dtype=np.float32)
        labels = np.full(CONTEXT_TOKENS, -100, dtype=np.int64)
        valid = np.zeros(CONTEXT_TOKENS, dtype=bool)
        loss_weight = np.zeros(CONTEXT_TOKENS, dtype=np.float32)
        stop = start + length
        features[:length] = record["features"][start:stop]
        labels[:length] = record["labels"][start:stop]
        valid[:length] = True
        loss_weight[:length] = 1.0 / self.coverage[record_index][start:stop]
        return {
            "features": torch.from_numpy(features),
            "labels": torch.from_numpy(labels),
            "valid": torch.from_numpy(valid),
            "loss_weight": torch.from_numpy(loss_weight),
            "record_index": torch.tensor(record_index, dtype=torch.long),
            "start": torch.tensor(start, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
        }


def install_legacy_import_shim() -> None:
    import pytorch_lightning.loggers as lightning_loggers
    from lightning_fabric.utilities.rank_zero import rank_zero_only
    from pytorch_lightning.loggers.logger import Logger

    lightning_loggers.LightningLoggerBase = Logger
    legacy_base = types.ModuleType("pytorch_lightning.loggers.base")
    legacy_base.rank_zero_experiment = rank_zero_only
    sys.modules["pytorch_lightning.loggers.base"] = legacy_base


def numerical_parity(example: np.ndarray) -> dict[str, Any]:
    native, _ = build_pretrained_encoder(CHECKPOINT)
    native.eval()
    install_legacy_import_shim()
    sys.path.insert(0, str(UPSTREAM))
    from src.models import UpstreamModel  # type: ignore  # noqa: PLC0415

    official = UpstreamModel(
        "TransformerEncoderNetwork", str(CHECKPOINT), cut_layers=4
    ).eval()
    tensor = torch.from_numpy(example[:CONTEXT_TOKENS]).unsqueeze(0)
    with torch.inference_mode():
        expected = official(tensor)
        actual = native(tensor)
    difference = (expected - actual).abs()
    result = {
        "shape": list(actual.shape),
        "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "all_finite": bool(torch.isfinite(actual).all()),
        "tolerance": 1e-5,
        "passed": bool(float(difference.max()) <= 1e-5),
    }
    del official, native, expected, actual
    gc.collect()
    if not result["passed"]:
        raise RuntimeError(f"Torch-2 adapter failed official parity: {result}")
    return result


def validation_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    records: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[int, np.ndarray], float, float]:
    model.eval()
    probability_sum = {
        index: np.zeros((len(record["labels"]), len(CLASS_NAMES)), dtype=np.float64)
        for index, record in enumerate(records)
        if record["partition"] == "validation"
    }
    probability_count = {
        index: np.zeros(len(record["labels"]), dtype=np.int64)
        for index, record in enumerate(records)
        if record["partition"] == "validation"
    }
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x, key_padding_mask=~valid)
            loss = F.cross_entropy(
                logits.float().reshape(-1, len(CLASS_NAMES)),
                labels.reshape(-1),
                weight=torch.as_tensor(CLASS_WEIGHTS, device=device),
                ignore_index=-100,
                reduction="sum",
            )
            total_loss += float(loss)
            total_tokens += int(valid.sum())
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row in range(len(x)):
                record_index = int(batch["record_index"][row])
                start = int(batch["start"][row])
                length = int(batch["length"][row])
                probability_sum[record_index][start : start + length] += probabilities[
                    row, :length
                ]
                probability_count[record_index][start : start + length] += 1
    averaged = {}
    for record_index, values in probability_sum.items():
        counts = probability_count[record_index]
        if np.any(counts == 0):
            raise AssertionError("Validation probability aggregation has holes")
        averaged[record_index] = values / counts[:, None]
    truths = np.concatenate([records[index]["labels"] for index in averaged])
    predictions = np.concatenate(
        [averaged[index].argmax(axis=1) for index in averaged]
    )
    subjects = np.concatenate(
        [
            np.repeat(records[index]["subject_id"], len(records[index]["labels"]))
            for index in averaged
        ]
    )
    score = participant_macro_f1(truths, predictions, subjects)
    return averaged, float(total_loss / total_tokens), score


def train_arm(
    arm: str,
    records: list[dict[str, Any]],
    train_loader: DataLoader,
    validation_loader: DataLoader,
    head_state: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    set_seed(SEED)
    if arm == "pretrained":
        encoder, checkpoint_metadata = build_pretrained_encoder(CHECKPOINT)
    elif arm == "scratch":
        encoder = MonoSelfPABEncoder()
        checkpoint_metadata = None
    else:
        raise ValueError(arm)
    model = MonoSelfPABToddlerClassifier(encoder, classes=len(CLASS_NAMES))
    model.head.load_state_dict(head_state, strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"name": "encoder", "params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"name": "head", "params": model.head.parameters(), "lr": HEAD_LR},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=[1e-6, 1e-5],
    )
    scaler = torch.amp.GradScaler("cuda")
    stopper = EarlyStoppingState(EARLY_STOPPING_PATIENCE, MIN_DELTA)
    arm_dir = OUTPUT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = arm_dir / "best_checkpoint.pt"
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, MAX_EPOCHS + 1):
        if epoch <= WARMUP_EPOCHS:
            fraction = 0.1 + 0.9 * (epoch - 1) / (WARMUP_EPOCHS - 1)
            optimizer.param_groups[0]["lr"] = ENCODER_LR * fraction
            optimizer.param_groups[1]["lr"] = HEAD_LR * fraction
        model.train()
        training_started = time.perf_counter()
        loss_numerator = 0.0
        loss_denominator = 0.0
        for batch in train_loader:
            x = batch["features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            overlap_weight = batch["loss_weight"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x, key_padding_mask=~valid)
                token_loss = F.cross_entropy(
                    logits.reshape(-1, len(CLASS_NAMES)),
                    labels.reshape(-1),
                    weight=torch.as_tensor(CLASS_WEIGHTS, device=device),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(labels)
                denominator = overlap_weight.sum().clamp_min(1.0)
                loss = (token_loss * overlap_weight).sum() / denominator
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_numerator += float((token_loss.detach() * overlap_weight).sum())
            loss_denominator += float(denominator)
        train_seconds = time.perf_counter() - training_started
        validation_started = time.perf_counter()
        probabilities, validation_loss, validation_score = validation_predictions(
            model, validation_loader, records, device
        )
        validation_seconds = time.perf_counter() - validation_started
        meaningful = stopper.update(
            validation_score, epoch, count_patience=epoch > WARMUP_EPOCHS
        )
        if meaningful:
            torch.save(
                {
                    "arm": arm,
                    "epoch": epoch,
                    "validation_participant_macro_f1": validation_score,
                    "model_state": {
                        name: tensor.detach().cpu()
                        for name, tensor in model.state_dict().items()
                    },
                    "checkpoint_metadata": checkpoint_metadata,
                },
                checkpoint_path,
            )
        lr_before = [float(group["lr"]) for group in optimizer.param_groups]
        if epoch >= WARMUP_EPOCHS:
            scheduler.step(validation_score)
        lr_after = [float(group["lr"]) for group in optimizer.param_groups]
        history.append(
            {
                "arm": arm,
                "epoch": epoch,
                "phase": "warmup" if epoch <= WARMUP_EPOCHS else "scheduled",
                "train_loss": loss_numerator / loss_denominator,
                "validation_loss": validation_loss,
                "validation_participant_macro_f1": validation_score,
                "encoder_lr_before": lr_before[0],
                "head_lr_before": lr_before[1],
                "encoder_lr_after": lr_after[0],
                "head_lr_after": lr_after[1],
                "meaningful_improvement": meaningful,
                "bad_epochs": stopper.bad_epochs,
                "best_epoch": stopper.best_epoch,
                "best_validation_participant_macro_f1": stopper.best_score,
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
            }
        )
        pd.DataFrame(history).to_csv(arm_dir / "training_history.csv", index=False)
        print(
            f"[{arm}] epoch={epoch:03d} train={history[-1]['train_loss']:.4f} "
            f"val={validation_score:.4f} best={stopper.best_score:.4f} "
            f"bad={stopper.bad_epochs}/{EARLY_STOPPING_PATIENCE}",
            flush=True,
        )
        if stopper.should_stop:
            break
    stored = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(stored["model_state"], strict=True)
    best_probabilities, best_loss, best_score = validation_predictions(
        model, validation_loader, records, device
    )
    prediction_path = arm_dir / "validation_predictions.npz"
    np.savez_compressed(
        prediction_path,
        **{f"record_{index}": value.astype(np.float32) for index, value in best_probabilities.items()},
    )
    result = {
        "arm": arm,
        "status": "complete",
        "stop_reason": "early_stopping" if stopper.should_stop else "maximum_epochs",
        "epochs_completed": len(history),
        "best_epoch": int(stored["epoch"]),
        "best_validation_participant_macro_f1": best_score,
        "best_validation_loss_diagnostic": best_loss,
        "wall_clock_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "prediction_sha256": sha256_file(prediction_path),
    }
    write_json(arm_dir / "training_summary.json", result)
    del model, optimizer, scheduler, scaler, stored
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_arm_probabilities(arm: str) -> dict[int, np.ndarray]:
    stored = np.load(OUTPUT / arm / "validation_predictions.npz")
    return {int(key.split("_")[1]): stored[key] for key in stored.files}


def evaluation_rows(
    probabilities: dict[int, np.ndarray], records: list[dict[str, Any]], arm: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    all_truth: list[np.ndarray] = []
    all_prediction: list[np.ndarray] = []
    all_subjects: list[np.ndarray] = []
    bounds: list[tuple[int, int]] = []
    offset = 0
    prediction_rows: list[dict[str, Any]] = []
    for record_index in sorted(probabilities):
        record = records[record_index]
        mask = record["common_harnet5"]
        truth = record["labels"][mask]
        probs = probabilities[record_index][mask]
        prediction = probs.argmax(axis=1)
        centers = record["centers"][mask]
        all_truth.append(truth)
        all_prediction.append(prediction)
        all_subjects.append(np.repeat(record["subject_id"], len(truth)))
        bounds.append((offset, offset + len(truth)))
        offset += len(truth)
        for center, target, predicted, prob in zip(centers, truth, prediction, probs):
            prediction_rows.append(
                {
                    "arm": arm,
                    "subject_id": record["subject_id"],
                    "record_index": record_index,
                    "center_sample_50hz": int(center),
                    "y_true": int(target),
                    "y_pred": int(predicted),
                    **{f"prob_{name}": float(prob[index]) for index, name in enumerate(CLASS_NAMES)},
                }
            )
    truth = np.concatenate(all_truth)
    prediction = np.concatenate(all_prediction)
    subjects = np.concatenate(all_subjects)
    true_segments = run_length_segments(truth, bounds)
    predicted_segments = run_length_segments(prediction, bounds)
    metrics: dict[str, Any] = {
        "arm": arm,
        "common_support_tokens": int(len(truth)),
        "common_support_seconds": float(len(truth) * 0.5),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1_all_classes": float(
            f1_score(truth, prediction, labels=np.arange(5), average="macro", zero_division=0)
        ),
        "weighted_f1": float(f1_score(truth, prediction, average="weighted", zero_division=0)),
        "participant_macro_f1_present_classes": participant_macro_f1(
            truth, prediction, subjects
        ),
        "normalized_edit_score": normalized_edit_score(true_segments, predicted_segments),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=np.arange(5)).tolist(),
    }
    for threshold in (0.10, 0.25, 0.50):
        metrics[f"segmental_f1_at_{int(threshold * 100)}"] = segment_f1_counts(
            true_segments, predicted_segments, threshold
        )[3]
    for kind in ("onset", "offset"):
        actual = boundary_events(true_segments, kind, 0.5)
        estimated = boundary_events(predicted_segments, kind, 0.5)
        metrics[f"{kind}_boundary_f1_tolerance_1s"] = boundary_f1_counts(
            actual, estimated, 1.0
        )[3]
    for class_id, class_name in enumerate(CLASS_NAMES):
        metrics[f"f1_{class_name}"] = float(
            f1_score(truth == class_id, prediction == class_id, zero_division=0)
        )
    duration_errors = []
    participant_rows = []
    for subject in sorted(np.unique(subjects), key=int):
        selected = subjects == subject
        actual = truth[selected]
        estimated = prediction[selected]
        participant_rows.append(
            {
                "arm": arm,
                "subject_id": subject,
                "tokens": int(selected.sum()),
                "macro_f1_present_classes": float(
                    f1_score(
                        actual,
                        estimated,
                        labels=np.unique(actual),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "accuracy": float(accuracy_score(actual, estimated)),
            }
        )
        for class_id in range(5):
            duration_errors.append(
                abs(float(np.sum(actual == class_id) - np.sum(estimated == class_id)))
                * 0.5
            )
    metrics["participant_class_duration_mae_seconds"] = float(np.mean(duration_errors))
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT / arm / "common_support_predictions.csv", index=False
    )
    return metrics, pd.DataFrame(participant_rows)


def paired_bootstrap(participants: pd.DataFrame) -> dict[str, Any]:
    pivot = participants.pivot(
        index="subject_id", columns="arm", values="macro_f1_present_classes"
    )
    deltas = (pivot["pretrained"] - pivot["scratch"]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(SEED)
    draws = rng.choice(deltas, size=(10_000, len(deltas)), replace=True).mean(axis=1)
    pivot.assign(pretrained_minus_scratch=deltas).reset_index().to_csv(
        OUTPUT / "paired_participant_macro_f1.csv", index=False
    )
    return {
        "participants": len(deltas),
        "pretrained_minus_scratch_mean": float(deltas.mean()),
        "bootstrap_95ci_low": float(np.quantile(draws, 0.025)),
        "bootstrap_95ci_high": float(np.quantile(draws, 0.975)),
        "pretrained_better_subjects": int(np.sum(deltas > 0)),
        "tied_subjects": int(np.sum(deltas == 0)),
        "scratch_better_subjects": int(np.sum(deltas < 0)),
    }


def main() -> None:
    global OUTPUT, SEED
    args = parse_args()
    OUTPUT = PROJECT / args.output_name
    SEED = int(args.seed)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runtime = configure_runtime()
    set_seed(SEED)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    train_subjects = [str(value) for value in split["train_subjects"]]
    validation_subjects = [str(value) for value in split["validation_subjects"]]
    outer_test_subjects = [str(value) for value in split["outer_test_subjects"]]
    if (set(train_subjects) | set(validation_subjects)) & set(outer_test_subjects):
        raise RuntimeError("Development/outer-test subject overlap")
    protocol = {
        "experiment": args.experiment_name,
        "status": "RUNNING",
        "started_utc": utc_now(),
        "authorized": True,
        "outer_fold": 0,
        "inner_validation_fold": 0,
        "train_subjects": train_subjects,
        "validation_subjects": validation_subjects,
        "outer_test_subject_ids_used_for_disjointness_only": outer_test_subjects,
        "outer_test_sensor_arrays_opened": False,
        "arms": ["pretrained", "scratch"],
        "sampling_hz": 50,
        "channels": ["x", "y", "z"],
        "preprocessing": "official Hann STFT n_fft=50 hop=25 center=False magnitude; HUNT4_B normalization",
        "context_seconds": 60,
        "context_tokens": CONTEXT_TOKENS,
        "stride_seconds": 30,
        "stride_tokens": STRIDE_TOKENS,
        "overlap_loss_correction": "inverse chunk appearance count per token",
        "validation_overlap_reconciliation": "mean probabilities before scoring",
        "architecture": "official 4-layer 1500D 6-head Transformer plus 1500-1028-5 ReLU token head",
        "optimizer": "AdamW",
        "encoder_lr": ENCODER_LR,
        "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_epochs": WARMUP_EPOCHS,
        "scheduler_patience": SCHEDULER_PATIENCE,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "maximum_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "gradient_clip_norm": 1.0,
        "automatic_mixed_precision": True,
        "class_weights": CLASS_WEIGHTS.tolist(),
        "augmentation": None,
        "postprocessing": None,
        "seed": SEED,
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "runtime": runtime,
    }
    write_json(OUTPUT / "protocol.json", protocol)
    write_json(
        OUTPUT / "run_state.json",
        {"status": "RUNNING", "stage": "development_cache", "outer_test_accessed": False},
    )
    records, cache_summary = build_development_cache(train_subjects, validation_subjects)
    write_json(OUTPUT / "development_cache_summary.json", cache_summary)
    parity = numerical_parity(records[0]["features"])
    write_json(OUTPUT / "torch2_adapter_parity.json", parity)
    train_dataset = ChunkDataset(records, "train")
    validation_dataset = ChunkDataset(records, "validation")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    set_seed(SEED)
    head_state = deepcopy(ToddlerTokenHead().state_dict())
    device = torch.device("cuda:0")
    summaries = []
    for arm in ("pretrained", "scratch"):
        write_json(
            OUTPUT / "run_state.json",
            {"status": "RUNNING", "stage": f"training_{arm}", "outer_test_accessed": False},
        )
        # Recreate the generator so both arms see an identical chunk order.
        train_loader.sampler.generator = torch.Generator().manual_seed(SEED)
        summaries.append(
            train_arm(
                arm,
                records,
                train_loader,
                validation_loader,
                head_state,
                device,
            )
        )
    metric_rows = []
    participant_parts = []
    for arm in ("pretrained", "scratch"):
        metrics, participant = evaluation_rows(
            load_arm_probabilities(arm), records, arm
        )
        metric_rows.append(metrics)
        participant_parts.append(participant)
        write_json(OUTPUT / arm / "common_support_metrics.json", metrics)
    participants = pd.concat(participant_parts, ignore_index=True)
    participants.to_csv(OUTPUT / "participant_metrics.csv", index=False)
    bootstrap = paired_bootstrap(participants)
    metrics_by_arm = {row["arm"]: row for row in metric_rows}
    pretrained = metrics_by_arm["pretrained"]
    scratch = metrics_by_arm["scratch"]
    promotion = {
        "stable_finite_protocol_clean": all(
            np.isfinite(row["participant_macro_f1_present_classes"])
            for row in metric_rows
        ),
        "pretrained_minus_scratch_participant_macro_f1": float(
            pretrained["participant_macro_f1_present_classes"]
            - scratch["participant_macro_f1_present_classes"]
        ),
        "pretrained_beats_scratch_by_at_least_0_030": bool(
            pretrained["participant_macro_f1_present_classes"]
            - scratch["participant_macro_f1_present_classes"]
            >= 0.030
        ),
        "harnet5_comparator_pending_separate_inference_stage": True,
        "decision": "PENDING_MATCHED_HARNET5_INFERENCE",
    }
    final = {
        "experiment": protocol["experiment"],
        "status": "TRAINING_ARMS_COMPLETE",
        "completed_utc": utc_now(),
        "outer_test_sensor_arrays_opened": False,
        "cache": cache_summary,
        "adapter_parity": parity,
        "training": summaries,
        "common_support_metrics": metrics_by_arm,
        "paired_participant_bootstrap": bootstrap,
        "promotion_gate_partial": promotion,
    }
    write_json(OUTPUT / "experiment37_training_summary.json", final)
    pd.DataFrame(metric_rows).drop(columns=["confusion_matrix"]).to_csv(
        OUTPUT / "common_support_metrics.csv", index=False
    )
    write_json(
        OUTPUT / "run_state.json",
        {
            "status": "TRAINING_ARMS_COMPLETE",
            "stage": "matched_harnet5_inference_pending",
            "outer_test_accessed": False,
        },
    )
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
