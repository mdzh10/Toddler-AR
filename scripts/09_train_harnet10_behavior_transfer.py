"""Five-fold controlled HaRNet transfer evaluation."""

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
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.deep_data import (  # noqa: E402
    load_frozen_timing_split,
    load_timelines,
    seed_worker,
)
from toddler_ar.deep_training import (  # noqa: E402
    EarlyStoppingState,
    assign_purity_stratum,
    balanced_class_weights,
    participant_macro_f1,
    participant_metric_rows,
)
from toddler_ar.harnet import (  # noqa: E402
    HaRNetWindowDataset,
    build_harnet,
    keep_frozen_encoder_in_eval,
    optimizer_parameter_groups,
    resample_timeline_for_harnet,
    sha256_file,
)

CLASS_NAMES = (
    "Carried",
    "Sedentary",
    "Postural_Nonlocomotion",
    "Non_Walking_Movement",
    "Walk_Run",
)
ARMS = ("scratch", "pretrained_frozen", "pretrained_finetune")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "harnet10_behavior_transfer.yaml",
    )
    parser.add_argument("--arm", choices=ARMS, default=None)
    parser.add_argument("--outer-fold", type=int, choices=range(5), default=None)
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
        "determinism": "best effort; PyTorch warnings retained in run log",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "tf32": True,
    }


def build_loader(
    dataset: HaRNetWindowDataset,
    batch_size: int,
    training: bool,
    workers: int,
    config: dict[str, Any],
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    compute = config["compute"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=bool(compute["pin_memory"]),
        persistent_workers=bool(compute["persistent_workers"]) and workers > 0,
        prefetch_factor=int(compute["prefetch_factor"]) if workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


def convert_timelines(
    timelines: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    data = config["data"]
    return {
        subject: resample_timeline_for_harnet(
            timeline,
            source_hz=int(data["source_sampling_hz"]),
            target_hz=int(data["model_sampling_hz"]),
            clip_g=float(data["clip_g"]),
        )
        for subject, timeline in timelines.items()
    }


def train_epoch(
    model: torch.nn.Module,
    arm: str,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    config: dict[str, Any],
    epoch: int,
    seed: int,
) -> tuple[float, float]:
    model.train()
    keep_frozen_encoder_in_eval(model, arm)
    if loader.generator is not None:
        loader.generator.manual_seed(seed + epoch)
    started = perf_counter()
    total_loss = 0.0
    examples = 0
    amp = bool(config["training"]["automatic_mixed_precision"])
    for acceleration, behavior in loader:
        acceleration = acceleration.cuda(non_blocking=True)
        behavior = behavior.cuda(non_blocking=True)
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(acceleration)
            loss = F.cross_entropy(
                logits,
                behavior,
                weight=class_weights,
                label_smoothing=float(config["training"]["label_smoothing"]),
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            float(config["training"]["gradient_clip_norm"]),
        )
        scaler.step(optimiser)
        scaler.update()
        batch = int(acceleration.shape[0])
        total_loss += float(loss.detach()) * batch
        examples += batch
    torch.cuda.synchronize()
    return total_loss / examples, perf_counter() - started


@torch.inference_mode()
def infer(
    model: torch.nn.Module,
    arm: str,
    loader: DataLoader,
    class_weights: torch.Tensor,
    amp: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    keep_frozen_encoder_in_eval(model, arm)
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    total_loss = 0.0
    examples = 0
    started = perf_counter()
    for acceleration, behavior in loader:
        acceleration = acceleration.cuda(non_blocking=True)
        behavior_gpu = behavior.cuda(non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(acceleration)
            loss = F.cross_entropy(logits, behavior_gpu, weight=class_weights)
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(behavior.numpy())
        batch = int(acceleration.shape[0])
        total_loss += float(loss) * batch
        examples += batch
    torch.cuda.synchronize()
    return (
        np.concatenate(probabilities),
        np.concatenate(targets),
        total_loss / examples,
        perf_counter() - started,
    )


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def checkpoint_payload(
    epoch: int,
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    stopping: EarlyStoppingState,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimiser_state": optimiser.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "early_stopping": asdict(stopping),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def restore_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
) -> tuple[int, EarlyStoppingState]:
    checkpoint = torch.load(path, map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimiser.load_state_dict(checkpoint["optimiser_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    scaler.load_state_dict(checkpoint["scaler_state"])
    stopping = EarlyStoppingState(**checkpoint["early_stopping"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    return int(checkpoint["epoch"]) + 1, stopping


def metadata_frame(
    dataset: HaRNetWindowDataset,
    probabilities: np.ndarray,
    outer_fold: int,
    arm: str,
    model_hz: int,
    source_hz: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row_index, (subject, start) in enumerate(dataset.index):
        timeline = dataset.timelines[subject]
        centre = start + dataset.length // 2
        stop = start + dataset.length
        truth = int(timeline.behaviour[centre])
        purity = float(np.mean(timeline.behaviour[start:stop] == truth))
        row: dict[str, Any] = {
            "subject_id": subject,
            "timestamp_seconds": centre / model_hz,
            "center_sample_50hz": int(round(centre * source_hz / model_hz)),
            "outer_fold": outer_fold,
            "arm": arm,
            "context_seconds": dataset.length / model_hz,
            "y_true": truth,
            "y_pred": int(np.argmax(probabilities[row_index])),
            "transient_true": int(timeline.transient[centre]),
            "window_purity": purity,
        }
        for class_id in range(len(CLASS_NAMES)):
            row[f"prob_class_{class_id}"] = float(probabilities[row_index, class_id])
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["purity_stratum"] = assign_purity_stratum(frame["window_purity"].to_numpy())
    return frame


def run_arm_fold(
    arm: str,
    outer_fold: int,
    config: dict[str, Any],
    output_directory: Path,
    runtime: dict[str, Any],
    upstream_root: Path,
    checkpoint: Path,
) -> None:
    fold_directory = output_directory / arm / f"outer_fold_{outer_fold}"
    complete_path = fold_directory / "_COMPLETE"
    if complete_path.exists():
        print(f"[resume] {arm} outer fold {outer_fold} already complete", flush=True)
        return
    fold_directory.mkdir(parents=True, exist_ok=True)
    started_utc = utc_now()
    fold_started = perf_counter()
    data = config["data"]
    training = config["training"]
    model_hz = int(data["model_sampling_hz"])
    source_hz = int(data["source_sampling_hz"])
    context_samples = int(data["context_seconds"]) * model_hz
    training_hop = int(round(context_samples * (1 - float(data["training_overlap_fraction"]))))
    prediction_hop = int(round(float(data["prediction_grid_seconds"]) * model_hz))
    common_half = int(round(float(data["common_edge_support_seconds"]) * model_hz))
    seed = int(training["seed"]) + outer_fold * 1000
    set_seed(seed)

    split = load_frozen_timing_split(
        PROJECT_ROOT / str(data["outer_folds_csv"]),
        PROJECT_ROOT / str(data["inner_folds_csv"]),
        outer_test_fold=outer_fold,
        inner_validation_fold=int(data["inner_validation_fold"]),
    )
    split_payload = asdict(split)
    split_payload["outer_test_loaded_before_checkpoint_lock"] = False
    (fold_directory / "subject_split.json").write_text(
        json.dumps(split_payload, indent=2), encoding="utf-8"
    )
    timeline_path = PROJECT_ROOT / str(data["timeline_h5"])
    development_subjects = tuple(sorted(split.train_subjects + split.validation_subjects))
    source_timelines, load_seconds = load_timelines(timeline_path, development_subjects)
    if set(source_timelines) & set(split.outer_test_subjects):
        raise RuntimeError("Outer-test data loaded before checkpoint lock")
    converted = convert_timelines(source_timelines, config)
    train_timelines = {subject: converted[subject] for subject in split.train_subjects}
    validation_timelines = {subject: converted[subject] for subject in split.validation_subjects}
    train_dataset = HaRNetWindowDataset(
        train_timelines,
        sampling_hz=model_hz,
        context_seconds=int(data["context_seconds"]),
        hop_samples=training_hop,
        common_edge_half_samples=common_half,
    )
    validation_dataset = HaRNetWindowDataset(
        validation_timelines,
        sampling_hz=model_hz,
        context_seconds=int(data["context_seconds"]),
        hop_samples=prediction_hop,
        common_edge_half_samples=common_half,
    )
    counts, weight_values = balanced_class_weights(
        np.asarray(train_dataset.targets),
        len(CLASS_NAMES),
        float(training["class_weight_minimum"]),
        float(training["class_weight_maximum"]),
    )
    preparation = {
        "h5_load_seconds": load_seconds,
        "normalisation": "none",
        "clip_g": float(data["clip_g"]),
        "training_windows": len(train_dataset),
        "validation_windows": len(validation_dataset),
        "training_window_class_counts": counts.tolist(),
        "training_window_class_weights": weight_values.tolist(),
        "model_sampling_hz": model_hz,
        "training_hop_samples_model_rate": training_hop,
        "validation_hop_samples_model_rate": prediction_hop,
        "common_edge_half_samples_model_rate": common_half,
    }
    (fold_directory / "preparation_summary.json").write_text(
        json.dumps(preparation, indent=2), encoding="utf-8"
    )

    workers = int(runtime["dataloader_workers"])
    batch_size = int(training["batch_size"])
    train_loader = build_loader(train_dataset, batch_size, True, workers, config, seed)
    validation_loader = build_loader(
        validation_dataset, batch_size, False, workers, config, seed + 1
    )
    set_seed(seed)
    model, model_metadata = build_harnet(
        arm=arm,
        upstream_root=upstream_root,
        checkpoint=checkpoint,
        expected_checkpoint_sha256=str(config["upstream"]["checkpoint_sha256"]),
        context_seconds=int(data["context_seconds"]),
        num_classes=len(CLASS_NAMES),
        adaptive_temporal_pool=bool(config["model"].get("adaptive_temporal_pool", False)),
    )
    groups = optimizer_parameter_groups(
        model,
        arm,
        float(training["encoder_learning_rate"]),
        float(training["classifier_learning_rate"]),
    )
    base_learning_rates = [float(group["lr"]) for group in groups]
    optimiser = torch.optim.AdamW(
        [{"params": group["params"], "lr": group["lr"]} for group in groups],
        weight_decay=float(training["weight_decay"]),
    )
    model = model.cuda()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="max",
        factor=float(training["scheduler_factor"]),
        patience=int(training["scheduler_patience"]),
        threshold=float(training["meaningful_macro_f1_delta"]),
        threshold_mode="abs",
        min_lr=float(training["minimum_learning_rate"]),
    )
    amp = bool(training["automatic_mixed_precision"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    class_weights = torch.tensor(weight_values, dtype=torch.float32, device="cuda")
    stopping = EarlyStoppingState(
        patience=int(training["early_stopping_patience"]),
        min_delta=float(training["meaningful_macro_f1_delta"]),
    )
    last_checkpoint = fold_directory / "last_checkpoint.pt"
    best_checkpoint = fold_directory / "best_checkpoint.pt"
    history_path = fold_directory / "training_history.csv"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    start_epoch = 1
    if last_checkpoint.exists():
        start_epoch, stopping = restore_checkpoint(
            last_checkpoint, model, optimiser, scheduler, scaler
        )
        print(f"[{arm} fold {outer_fold}] resuming at epoch {start_epoch}", flush=True)

    warmup_epochs = int(training["warmup_epochs"])
    stop_reason = "maximum_epochs"
    for epoch in range(start_epoch, int(training["maximum_epochs"]) + 1):
        if epoch <= warmup_epochs:
            progress = 1.0 if warmup_epochs <= 1 else (epoch - 1) / (warmup_epochs - 1)
            fraction = float(training["warmup_start_fraction"]) + (
                1 - float(training["warmup_start_fraction"])
            ) * progress
            for group, base_lr in zip(optimiser.param_groups, base_learning_rates):
                group["lr"] = base_lr * fraction
        train_loss, train_seconds = train_epoch(
            model, arm, train_loader, optimiser, scaler, class_weights, config, epoch, seed
        )
        probability, truth, validation_loss, validation_seconds = infer(
            model, arm, validation_loader, class_weights, amp
        )
        prediction = np.argmax(probability, axis=1)
        validation_subjects = np.asarray([subject for subject, _ in validation_dataset.index])
        validation_score = participant_macro_f1(truth, prediction, validation_subjects)
        count_patience = epoch > warmup_epochs
        improved = stopping.update(validation_score, epoch, count_patience)
        before_lrs = [float(group["lr"]) for group in optimiser.param_groups]
        if count_patience:
            scheduler.step(validation_score)
        after_lrs = [float(group["lr"]) for group in optimiser.param_groups]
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
                "arm": arm,
                "outer_fold": outer_fold,
                "epoch": epoch,
                "phase": "warmup" if epoch <= warmup_epochs else "scheduled",
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_participant_macro_f1": validation_score,
                "learning_rates_before_scheduler": json.dumps(before_lrs),
                "learning_rates_after_scheduler": json.dumps(after_lrs),
                "meaningful_improvement": improved,
                "bad_epochs": stopping.bad_epochs,
                "best_epoch": stopping.best_epoch,
                "best_validation_participant_macro_f1": stopping.best_score,
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        save_checkpoint(
            last_checkpoint,
            checkpoint_payload(epoch, model, optimiser, scheduler, scaler, stopping),
        )
        print(
            f"[{arm} fold {outer_fold}] epoch={epoch:03d} "
            f"train={train_loss:.4f} val={validation_loss:.4f} "
            f"participant_f1={validation_score:.4f} lr={after_lrs} "
            f"bad={stopping.bad_epochs}/{stopping.patience} "
            f"seconds={train_seconds + validation_seconds:.1f}",
            flush=True,
        )
        if count_patience and stopping.should_stop:
            stop_reason = "early_stopping"
            break

    if not best_checkpoint.exists():
        raise RuntimeError("No best HaRNet checkpoint was saved")
    locked = torch.load(best_checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(locked["model_state"])
    # Test subjects enter memory only after this arm/fold checkpoint is locked.
    source_test, test_load_seconds = load_timelines(timeline_path, split.outer_test_subjects)
    test_timelines = convert_timelines(source_test, config)
    test_dataset = HaRNetWindowDataset(
        test_timelines,
        sampling_hz=model_hz,
        context_seconds=int(data["context_seconds"]),
        hop_samples=prediction_hop,
        common_edge_half_samples=common_half,
    )
    test_loader = build_loader(test_dataset, batch_size, False, workers, config, seed + 2)
    test_probability, test_truth, test_loss, test_seconds = infer(
        model, arm, test_loader, class_weights, amp
    )
    predictions = metadata_frame(
        test_dataset, test_probability, outer_fold, arm, model_hz, source_hz
    )
    if not np.array_equal(test_truth, predictions["y_true"].to_numpy()):
        raise AssertionError("Inference targets and metadata disagree")
    predictions.to_csv(fold_directory / "oof_predictions.csv", index=False)
    participant = pd.DataFrame(
        participant_metric_rows(
            predictions["subject_id"].astype(str).to_numpy(),
            predictions["y_true"].to_numpy(),
            predictions["y_pred"].to_numpy(),
            predictions["outer_fold"].to_numpy(),
            CLASS_NAMES,
        )
    )
    participant.to_csv(fold_directory / "participant_metrics.csv", index=False)
    fold_summary = {
        "arm": arm,
        "outer_fold": outer_fold,
        "status": "complete",
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "wall_clock_seconds": perf_counter() - fold_started,
        "stop_reason": stop_reason,
        "epochs_completed": int(history[-1]["epoch"]),
        "best_epoch": int(locked["epoch"]),
        "best_validation_participant_macro_f1": float(locked["validation_participant_macro_f1"]),
        "test_loss_diagnostic_only": test_loss,
        "test_inference_seconds": test_seconds,
        "test_h5_load_seconds": test_load_seconds,
        "test_subjects": len(split.outer_test_subjects),
        "test_predictions": len(predictions),
        "test_used_once_after_checkpoint_lock": True,
        "participant_macro_f1_mean": float(
            participant["behavior_macro_f1_present_classes"].mean()
        ),
        **model_metadata,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    (fold_directory / "fold_summary.json").write_text(
        json.dumps(fold_summary, indent=2), encoding="utf-8"
    )
    complete_path.write_text(utc_now(), encoding="utf-8")
    del model, optimiser, scheduler, scaler, train_loader, validation_loader, test_loader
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


def aggregate_arm(arm: str, config: dict[str, Any], output_directory: Path) -> dict[str, Any] | None:
    arm_directory = output_directory / arm
    fold_paths = [arm_directory / f"outer_fold_{fold}" for fold in range(5)]
    if not all((path / "_COMPLETE").exists() for path in fold_paths):
        return None
    predictions = pd.concat(
        [pd.read_csv(path / "oof_predictions.csv") for path in fold_paths],
        ignore_index=True,
    ).sort_values(["subject_id", "timestamp_seconds"])
    if predictions["subject_id"].nunique() != 48:
        raise AssertionError(f"{arm} OOF predictions do not cover 48 subjects")
    predictions.to_csv(arm_directory / "oof_predictions.csv", index=False)
    participant = pd.DataFrame(
        participant_metric_rows(
            predictions["subject_id"].astype(str).to_numpy(),
            predictions["y_true"].to_numpy(),
            predictions["y_pred"].to_numpy(),
            predictions["outer_fold"].to_numpy(),
            CLASS_NAMES,
        )
    )
    participant.insert(0, "arm", arm)
    participant.to_csv(arm_directory / "participant_metrics.csv", index=False)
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
    ).to_csv(arm_directory / "pooled_per_class_metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=np.arange(5)),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(arm_directory / "pooled_confusion_matrix.csv")
    purity_rows: list[dict[str, Any]] = []
    for stratum in config["evaluation"]["purity_strata"]:
        group = predictions[predictions["purity_stratum"] == stratum]
        scores = []
        for _, subject_group in group.groupby("subject_id"):
            present = np.unique(subject_group["y_true"])
            _, _, score, _ = precision_recall_fscore_support(
                subject_group["y_true"],
                subject_group["y_pred"],
                labels=present,
                average="macro",
                zero_division=0,
            )
            scores.append(float(score))
        purity_rows.append(
            {
                "arm": arm,
                "purity_stratum": stratum,
                "predictions": len(group),
                "subjects": group["subject_id"].nunique(),
                "participant_macro_f1_mean": float(np.mean(scores)) if scores else np.nan,
                "diagnostic_only": True,
            }
        )
    pd.DataFrame(purity_rows).to_csv(
        arm_directory / "purity_stratified_metrics.csv", index=False
    )
    values = participant["behavior_macro_f1_present_classes"].to_numpy()
    fold_summaries = [
        json.loads((path / "fold_summary.json").read_text(encoding="utf-8"))
        for path in fold_paths
    ]
    summary = {
        "arm": arm,
        "subjects": 48,
        "oof_predictions": len(predictions),
        "participant_macro_f1": bootstrap_mean(
            values,
            int(config["evaluation"]["participant_bootstrap_replicates"]),
            int(config["training"]["seed"]),
        ),
        "participant_balanced_accuracy_mean": float(
            participant["behavior_balanced_accuracy"].mean()
        ),
        "participant_weighted_f1_mean": float(participant["behavior_weighted_f1"].mean()),
        "best_epochs": [row["best_epoch"] for row in fold_summaries],
        "epochs_completed": [row["epochs_completed"] for row in fold_summaries],
        "stop_reasons": [row["stop_reason"] for row in fold_summaries],
    }
    (arm_directory / "arm_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (arm_directory / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
    return summary


def paired_contrast(
    left: pd.Series,
    right: pd.Series,
    name: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    difference = left.to_numpy() - right.to_numpy()
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, difference.size, size=(replicates, difference.size))
    means = difference[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "contrast": name,
        "mean_paired_delta_macro_f1": float(difference.mean()),
        "median_paired_delta_macro_f1": float(np.median(difference)),
        "bootstrap_95ci_low": float(low),
        "bootstrap_95ci_high": float(high),
        "participants_improved": int(np.sum(difference > 0)),
        "participants_tied": int(np.sum(difference == 0)),
        "participants_worse": int(np.sum(difference < 0)),
        "inferential_p_value_deferred_to_final_model_family_analysis": True,
    }


def aggregate_experiment(config: dict[str, Any], output_directory: Path) -> None:
    data = config["data"]
    arms = tuple(str(arm) for arm in config["model"]["arms"])
    arm_summaries = {
        arm: aggregate_arm(arm, config, output_directory) for arm in arms
    }
    if any(summary is None for summary in arm_summaries.values()):
        print("Not all HaRNet arms are complete; experiment aggregation deferred.", flush=True)
        return
    metric_frames = []
    prediction_keys: pd.DataFrame | None = None
    for arm in arms:
        frame = pd.read_csv(output_directory / arm / "participant_metrics.csv")
        metric_frames.append(frame)
        predictions = pd.read_csv(output_directory / arm / "oof_predictions.csv")
        keys = predictions[["subject_id", "timestamp_seconds", "outer_fold", "y_true"]].reset_index(drop=True)
        if prediction_keys is None:
            prediction_keys = keys
        elif not keys.equals(prediction_keys):
            raise AssertionError("HaRNet arms do not predict identical timestamps and targets")
    participant = pd.concat(metric_frames, ignore_index=True)
    participant.to_csv(output_directory / "participant_metrics_all_arms.csv", index=False)
    pivot = participant.pivot(
        index="subject_id", columns="arm", values="behavior_macro_f1_present_classes"
    ).sort_index()
    requested_contrasts = []
    if {"pretrained_finetune", "scratch"}.issubset(arms):
        requested_contrasts.append(
            ("pretrained_finetune", "scratch", "pretrained_finetune_minus_scratch")
        )
    if {"pretrained_frozen", "pretrained_finetune", "scratch"}.issubset(arms):
        requested_contrasts.extend(
            [
                ("pretrained_frozen", "scratch", "pretrained_frozen_minus_scratch"),
                (
                    "pretrained_finetune",
                    "pretrained_frozen",
                    "pretrained_finetune_minus_pretrained_frozen",
                ),
            ]
        )
    contrasts = [
        paired_contrast(
            pivot[left],
            pivot[right],
            name,
            int(config["evaluation"]["paired_participant_bootstrap_replicates"]),
            int(config["training"]["seed"]) + index,
        )
        for index, (left, right, name) in enumerate(requested_contrasts)
    ]
    if contrasts:
        pd.DataFrame(contrasts).to_csv(
            output_directory / "paired_arm_contrasts.csv", index=False
        )
    primary = contrasts[0] if contrasts else None
    context_comparison: dict[str, Any] | None = None
    context_comparator_name = config["model"].get("fixed_context_comparator")
    if context_comparator_name:
        comparator_root = PROJECT_ROOT / str(context_comparator_name)
        comparator_metrics = pd.read_csv(comparator_root / "participant_metrics.csv")
        comparator_metrics["subject_id"] = comparator_metrics["subject_id"].astype(str)
        current_metrics = participant[
            participant["arm"] == "pretrained_finetune"
        ].copy()
        current_metrics["subject_id"] = current_metrics["subject_id"].astype(str)
        current_series = current_metrics.set_index("subject_id")[
            "behavior_macro_f1_present_classes"
        ].sort_index()
        comparator_series = comparator_metrics.set_index("subject_id")[
            "behavior_macro_f1_present_classes"
        ].sort_index()
        if not current_series.index.equals(comparator_series.index):
            raise AssertionError("HaRNet context comparators cover different subjects")
        current_predictions = pd.read_csv(
            output_directory / "pretrained_finetune" / "oof_predictions.csv"
        )
        comparator_predictions = pd.read_csv(comparator_root / "oof_predictions.csv")
        key_columns = ["subject_id", "timestamp_seconds", "outer_fold", "y_true"]
        current_keys = current_predictions[key_columns].reset_index(drop=True)
        comparator_keys = comparator_predictions[key_columns].reset_index(drop=True)
        current_keys["subject_id"] = current_keys["subject_id"].astype(str)
        comparator_keys["subject_id"] = comparator_keys["subject_id"].astype(str)
        if not current_keys.equals(comparator_keys):
            raise AssertionError(
                "HaRNet5 and HaRNet10 do not predict identical timestamps and targets"
            )
        context_comparison = paired_contrast(
            current_series,
            comparator_series,
            "harnet5_finetuned_50hz_minus_harnet10_finetuned_50hz",
            int(config["evaluation"]["paired_participant_bootstrap_replicates"]),
            int(config["training"]["seed"]) + 20,
        )
        (output_directory / "paired_context_comparison.json").write_text(
            json.dumps(context_comparison, indent=2), encoding="utf-8"
        )
    sampling_rate_contrasts: list[dict[str, Any]] = []
    comparator_name = config["model"].get("fixed_primary_comparator")
    if comparator_name:
        comparator_root = PROJECT_ROOT / str(comparator_name)
        comparator: dict[str, pd.Series] = {}
        for arm in ("scratch", "pretrained_finetune"):
            old = pd.read_csv(comparator_root / arm / "participant_metrics.csv")
            old["subject_id"] = old["subject_id"].astype(str)
            comparator[arm] = old.set_index("subject_id")[
                "behavior_macro_f1_present_classes"
            ].sort_index()
        current = participant.copy()
        current["subject_id"] = current["subject_id"].astype(str)
        current_pivot = current.pivot(
            index="subject_id", columns="arm", values="behavior_macro_f1_present_classes"
        ).sort_index()
        if not all(current_pivot.index.equals(comparator[arm].index) for arm in comparator):
            raise AssertionError("The 30-Hz and 50-Hz participant sets differ")
        sampling_rate_contrasts = [
            paired_contrast(
                current_pivot[arm],
                comparator[arm],
                f"{arm}_50hz_minus_30hz",
                int(config["evaluation"]["paired_participant_bootstrap_replicates"]),
                int(config["training"]["seed"]) + 10 + index,
            )
            for index, arm in enumerate(("scratch", "pretrained_finetune"))
        ]
        sampling_rate_contrasts.append(
            paired_contrast(
                current_pivot["pretrained_finetune"] - current_pivot["scratch"],
                comparator["pretrained_finetune"] - comparator["scratch"],
                "transfer_gain_50hz_minus_transfer_gain_30hz",
                int(config["evaluation"]["paired_participant_bootstrap_replicates"]),
                int(config["training"]["seed"]) + 12,
            )
        )
        pd.DataFrame(sampling_rate_contrasts).to_csv(
            output_directory / "paired_sampling_rate_contrasts.csv", index=False
        )
    summary = {
        "experiment": str(config["experiment_name"]),
        "status": "PASS",
        "completed_utc": utc_now(),
        "model": f"OxWearables HaRNet{int(data['context_seconds'])}",
        "pretraining": str(config["upstream"]["pretraining_data"]),
        "input": (
            f"{int(data['context_seconds'])}-second XYZ at "
            f"{int(data['model_sampling_hz'])} Hz, clipped to +/-{float(data['clip_g']):g} g"
        ),
        "behavior_only": True,
        "outer_protocol": "frozen constrained duration-aware five-fold subject CV",
        "subjects": 48,
        "arms": arm_summaries,
        "primary_pretraining_contrast": primary,
        "fixed_context_comparison": context_comparison,
        "sampling_rate_sensitivity_contrasts": sampling_rate_contrasts,
        "raw_predictions_no_postprocessing": True,
        "purity_used_for_training_or_selection": False,
        "test_use": "once per arm/fold after validation checkpoint lock",
        "gpu": torch.cuda.get_device_name(0),
        "cpu_threads": os.cpu_count() or 1,
    }
    (output_directory / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_directory / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    global CLASS_NAMES
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    CLASS_NAMES = tuple(config.get("evaluation", {}).get("class_names", CLASS_NAMES))
    output_directory = PROJECT_ROOT / str(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 9 requires the approved CUDA GPU")
    if os.environ.get("CONDA_DEFAULT_ENV") != "torch2":
        raise RuntimeError("Experiment 9 must run inside torch2")
    runtime = configure_runtime(
        int(config["training"]["seed"]),
        int(config["compute"]["dataloader_workers"]),
    )
    shutil.copy2(config_path, output_directory / "config_snapshot.yaml")
    data = config["data"]
    upstream = config["upstream"]
    upstream_root = (PROJECT_ROOT / str(upstream["root"])).resolve()
    checkpoint = upstream_root / str(upstream["checkpoint"])
    architecture = upstream_root / str(upstream["architecture_source"])
    if sha256_file(checkpoint) != str(upstream["checkpoint_sha256"]):
        raise RuntimeError("Pinned HaRNet checkpoint hash failed")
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
        "timeline_sha256": sha256(PROJECT_ROOT / str(data["timeline_h5"])),
        "outer_split_sha256": sha256(PROJECT_ROOT / str(data["outer_folds_csv"])),
        "inner_split_sha256": sha256(PROJECT_ROOT / str(data["inner_folds_csv"])),
        "config_sha256": sha256(config_path),
        "upstream_checkpoint_sha256": sha256(checkpoint),
        "upstream_architecture_sha256": sha256(architecture),
        "upstream_commit": str(upstream["commit"]),
        "upstream_license": str(upstream["license"]),
    }
    (output_directory / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    arms = [args.arm] if args.arm else list(config["model"]["arms"])
    folds = [args.outer_fold] if args.outer_fold is not None else list(range(5))
    for arm in arms:
        for outer_fold in folds:
            run_arm_fold(
                str(arm), outer_fold, config, output_directory, runtime, upstream_root, checkpoint
            )
        aggregate_arm(str(arm), config, output_directory)
    aggregate_experiment(config, output_directory)


if __name__ == "__main__":
    main()
