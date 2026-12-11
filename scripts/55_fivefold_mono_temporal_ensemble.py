"""Experiment 55: five-fold MonoSelfPAB temporal late ensembles."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.nn import functional as F
from torch.utils.data import DataLoader


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "55_fivefold_mono_temporal_ensemble"
SPEC = PROJECT / "paper1_plan" / "EXPERIMENT55_FIVEFOLD_MONO_TEMPORAL_ENSEMBLE_PRELAUNCH.md"
SPLIT_ROOT = PROJECT / "15_harnet5_finetuned_50hz" / "pretrained_finetune"
H_MST_ROOT = PROJECT / "30_harnet5_mstcnpp_final"
H_CONFIG = PROJECT / "configs" / "harnet5_mstcnpp_final.yaml"
CLASS_NAMES = ("Carried", "Sedentary", "Postural_Nonlocomotion", "Non_Walking_Movement", "Walk_Run")
PROBABILITY_COLUMNS = [f"prob_class_{index}" for index in range(5)]
KEYS = ["subject_id", "block_id", "center_sample_50hz"]
BASE_SEED = 20260812
GATE_PENALTY = 0.01


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


E37 = load_module("experiment37_for_55", PROJECT / "scripts" / "37_monoselfpab_matched_onefold_screen.py")
E30 = load_module("experiment30_for_55", PROJECT / "scripts" / "30_harnet5_mstcnpp_final.py")
E29 = E30.E29


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(5), default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 55 requires CUDA")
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
        "cpu_cores": cpu_count, "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
    }


def block_id(record: dict[str, Any]) -> str:
    return (
        f"subject_{record['subject_id']}_block_{int(record['block_index']):03d}_"
        f"{int(record['source_start'])}_{int(record['source_stop'])}"
    )


def class_weights(records: list[dict[str, Any]], partition: str) -> np.ndarray:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    for record in records:
        if record["partition"] == partition:
            counts += np.bincount(record["labels"], minlength=len(CLASS_NAMES))[: len(CLASS_NAMES)]
    if np.any(counts == 0):
        raise RuntimeError(f"Missing class in {partition}: {counts.tolist()}")
    weights = np.sqrt(counts.sum() / (len(CLASS_NAMES) * counts.astype(np.float64)))
    weights /= weights.mean()
    weights = np.clip(weights, 0.5, 2.0)
    weights /= weights.mean()
    return weights.astype(np.float32)


def loaders(records: list[dict[str, Any]], seed: int) -> tuple[DataLoader, DataLoader]:
    train = E37.ChunkDataset(records, "train")
    validation = E37.ChunkDataset(records, "validation")
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=E37.BATCH_SIZE, shuffle=True, generator=generator, num_workers=0, pin_memory=True),
        DataLoader(validation, batch_size=E37.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True),
    )


def load_mono_model(checkpoint_path: Path) -> torch.nn.Module:
    encoder, _ = E37.build_pretrained_encoder(E37.CHECKPOINT)
    model = E37.MonoSelfPABToddlerClassifier(encoder, classes=len(CLASS_NAMES))
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def infer_mono(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    partition: str,
    include_embeddings: bool,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray] | None]:
    dataset = E37.ChunkDataset(records, partition)
    loader = DataLoader(dataset, batch_size=E37.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    indices = [index for index, record in enumerate(records) if record["partition"] == partition]
    probability_sum = {index: np.zeros((len(records[index]["labels"]), len(CLASS_NAMES)), np.float64) for index in indices}
    count = {index: np.zeros(len(records[index]["labels"]), np.int32) for index in indices}
    embedding_sum = (
        {index: np.zeros((len(records[index]["labels"]), 1500), np.float32) for index in indices}
        if include_embeddings else None
    )
    model.eval()
    for batch in loader:
        x = batch["features"].cuda(non_blocking=True)
        valid = batch["valid"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            embedding = model.encoder(x, key_padding_mask=~valid)
            logits = model.head(embedding)
        probability = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        embedding_cpu = embedding.float().cpu().numpy() if include_embeddings else None
        for row in range(len(x)):
            record_index = int(batch["record_index"][row])
            start = int(batch["start"][row])
            length = int(batch["length"][row])
            probability_sum[record_index][start : start + length] += probability[row, :length]
            count[record_index][start : start + length] += 1
            if embedding_sum is not None and embedding_cpu is not None:
                embedding_sum[record_index][start : start + length] += embedding_cpu[row, :length]
    for index in indices:
        if np.any(count[index] == 0):
            raise RuntimeError("Mono inference left uncovered tokens")
        probability_sum[index] /= count[index][:, None]
        if embedding_sum is not None:
            embedding_sum[index] /= count[index][:, None]
    return probability_sum, embedding_sum


def mono_frame(probabilities: dict[int, np.ndarray], records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for index, probability in probabilities.items():
        record = records[index]
        mask = record["common_harnet5"]
        frame = pd.DataFrame({
            "subject_id": str(record["subject_id"]), "block_id": block_id(record),
            "center_sample_50hz": record["centers"][mask], "y_true": record["labels"][mask],
            "y_pred": probability[mask].argmax(1),
        })
        for class_id in range(len(CLASS_NAMES)):
            frame[f"prob_class_{class_id}"] = probability[mask, class_id]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def mono_feature_blocks(
    embeddings: dict[int, np.ndarray], records: list[dict[str, Any]], subset_map: dict[str, str]
) -> list[Any]:
    blocks = []
    for index, values in embeddings.items():
        record = records[index]
        mask = record["common_harnet5"]
        if not np.any(mask):
            continue
        blocks.append(E30.FeatureBlock(
            key=block_id(record), subject_id=str(record["subject_id"]),
            subset=subset_map[record["partition"]],
            features=np.ascontiguousarray(values[mask], dtype=np.float32),
            centers_50hz=np.ascontiguousarray(record["centers"][mask], dtype=np.int64),
            labels=np.ascontiguousarray(record["labels"][mask], dtype=np.int64),
        ))
    return blocks


def train_mono_refit(
    records: list[dict[str, Any]], seed: int, head_state: dict[str, torch.Tensor],
    selection_dir: Path, output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "mono_final.pt"
    summary_path = output_dir / "refit_summary.json"
    if checkpoint.exists() and summary_path.exists():
        return checkpoint, json.loads(summary_path.read_text(encoding="utf-8"))
    history = pd.read_csv(selection_dir / "pretrained" / "training_history.csv")
    selected = torch.load(selection_dir / "pretrained" / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    locked_epoch = int(selected["epoch"])
    lr_encoder = history.set_index("epoch").loc[range(1, locked_epoch + 1), "encoder_lr_before"].to_numpy(float)
    lr_head = history.set_index("epoch").loc[range(1, locked_epoch + 1), "head_lr_before"].to_numpy(float)
    set_seed(seed)
    encoder, metadata = E37.build_pretrained_encoder(E37.CHECKPOINT)
    model = E37.MonoSelfPABToddlerClassifier(encoder, classes=len(CLASS_NAMES))
    model.head.load_state_dict(head_state, strict=True)
    model = model.cuda()
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": E37.ENCODER_LR},
        {"params": model.head.parameters(), "lr": E37.HEAD_LR},
    ], betas=(0.9, 0.999), eps=1e-8, weight_decay=E37.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")
    dataset = E37.ChunkDataset(records, "train")
    loader = DataLoader(dataset, batch_size=E37.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True)
    weights = torch.tensor(class_weights(records, "train"), dtype=torch.float32, device="cuda")
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, locked_epoch + 1):
        optimizer.param_groups[0]["lr"] = float(lr_encoder[epoch - 1])
        optimizer.param_groups[1]["lr"] = float(lr_head[epoch - 1])
        model.train()
        numerator = 0.0
        denominator_total = 0.0
        epoch_started = time.perf_counter()
        for batch in loader:
            x = batch["features"].cuda(non_blocking=True)
            labels = batch["labels"].cuda(non_blocking=True)
            valid = batch["valid"].cuda(non_blocking=True)
            overlap = batch["loss_weight"].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x, key_padding_mask=~valid)
                token_loss = F.cross_entropy(logits.reshape(-1, len(CLASS_NAMES)), labels.reshape(-1),
                                             weight=weights, ignore_index=-100, reduction="none").reshape_as(labels)
                denominator = overlap.sum().clamp_min(1.0)
                loss = (token_loss * overlap).sum() / denominator
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            numerator += float((token_loss.detach() * overlap).sum())
            denominator_total += float(denominator)
        rows.append({
            "epoch": epoch, "encoder_lr": lr_encoder[epoch - 1], "head_lr": lr_head[epoch - 1],
            "train_loss": numerator / denominator_total, "train_seconds": time.perf_counter() - epoch_started,
        })
        pd.DataFrame(rows).to_csv(output_dir / "refit_history.csv", index=False)
        print(f"[mono refit] epoch={epoch:03d}/{locked_epoch:03d} loss={rows[-1]['train_loss']:.4f}", flush=True)
    torch.save({
        "epoch": locked_epoch, "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "official_checkpoint_metadata": metadata,
    }, checkpoint)
    summary = {
        "locked_epoch": locked_epoch, "full_outer_refit": True,
        "checkpoint_sha256": sha256_file(checkpoint), "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    write_json(summary_path, summary)
    del model, optimizer, scaler, loader, dataset
    gc.collect(); torch.cuda.empty_cache()
    return checkpoint, summary


def temporal_config() -> dict[str, Any]:
    config = yaml.safe_load(H_CONFIG.read_text(encoding="utf-8"))
    config["model"]["input_channels"] = 1500
    config["model"]["role"] = "monoselfpab_dense_acausal_temporal_segmentation"
    config["training"]["seed"] = BASE_SEED + 55
    return config


def temporal_model(config: dict[str, Any]) -> torch.nn.Module:
    values = dict(config["model"])
    values.pop("name"); values.pop("role")
    return E30.BehaviorMSTCNPP(**values)


def train_temporal_selection(
    blocks: list[Any], fold: int, seed: int, output_dir: Path, config: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    training = [block for block in blocks if block.subset == "Training"]
    validation = [block for block in blocks if block.subset == "Validation"]
    summary_path = output_dir / "selection_summary.json"
    best_path = output_dir / "selection_best.pt"
    if summary_path.exists() and best_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model = temporal_model(config).cuda()
        payload = torch.load(best_path, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"], strict=True)
        validation_frame, _ = E30.infer_blocks(model, validation, config)
        validation_frame["subject_id"] = validation_frame["subject_id"].astype(str)
        del model
        gc.collect(); torch.cuda.empty_cache()
        return summary, validation_frame.sort_values(KEYS).reset_index(drop=True)
    if set(block.subject_id for block in training) & set(block.subject_id for block in validation):
        raise RuntimeError("Temporal selection subject leakage")
    statistics = E30.class_statistics(training, float(config["training"]["class_weight_maximum"]))
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    set_seed(seed)
    model = temporal_model(config).cuda()
    initial_hash = E30.state_sha256(model)
    optimizer = E30.make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=float(config["training"]["scheduler_factor"]),
        patience=int(config["training"]["scheduler_patience"]),
        threshold=float(config["training"]["meaningful_macro_f1_delta"]), threshold_mode="abs",
        min_lr=float(config["training"]["minimum_learning_rate"]),
    )
    stopping = E30.EarlyStoppingState(
        patience=int(config["training"]["early_stopping_patience"]),
        min_delta=float(config["training"]["meaningful_macro_f1_delta"]),
    )
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, int(config["training"]["maximum_epochs"]) + 1):
        if epoch <= int(config["training"]["warmup_epochs"]):
            lr = E30.warmup_lr(epoch, int(config["training"]["warmup_epochs"]),
                               float(config["training"]["learning_rate"]),
                               float(config["training"]["warmup_start_fraction"]))
            for group in optimizer.param_groups:
                group["lr"] = lr
        lr_used = float(optimizer.param_groups[0]["lr"])
        result = E30.train_epoch(model, training, optimizer, weights, config, epoch, seed)
        validation_frame, validation_seconds = E30.infer_blocks(model, validation, config)
        score = E30.participant_macro_f1(validation_frame)
        improved = stopping.update(score, epoch, count_patience=epoch > int(config["training"]["warmup_epochs"]))
        if epoch > int(config["training"]["warmup_epochs"]):
            scheduler.step(score)
        if improved:
            E30.save_checkpoint(best_path, {
                "epoch": epoch, "validation_participant_macro_f1": score,
                "model_state": model.state_dict(), "initial_state_sha256": initial_hash,
            })
        history.append({
            "outer_fold": fold, "epoch": epoch, "learning_rate_used": lr_used,
            "learning_rate_after_scheduler": float(optimizer.param_groups[0]["lr"]),
            "train_loss": result["loss"], "train_classification_loss": result["classification_loss"],
            "train_smoothing_loss": result["smoothing_loss"],
            "validation_participant_macro_f1": score, "meaningful_improvement": improved,
            "bad_epochs": stopping.bad_epochs, "best_epoch": stopping.best_epoch,
            "best_validation_participant_macro_f1": stopping.best_score,
            "train_seconds": result["seconds"], "validation_seconds": validation_seconds,
        })
        pd.DataFrame(history).to_csv(output_dir / "selection_history.csv", index=False)
        print(f"[mono+mst fold {fold} selection] epoch={epoch:03d} val={score:.4f} bad={stopping.bad_epochs}/35", flush=True)
        if epoch > int(config["training"]["warmup_epochs"]) and stopping.should_stop:
            break
    payload = torch.load(best_path, map_location="cuda", weights_only=False)
    model.load_state_dict(payload["model_state"])
    validation_frame, _ = E30.infer_blocks(model, validation, config)
    summary = {
        "status": "PASS", "best_epoch": int(payload["epoch"]),
        "best_validation_participant_macro_f1": float(E30.participant_macro_f1(validation_frame)),
        "epochs_completed": len(history), "initial_state_sha256": initial_hash,
        "training_subjects": len(set(block.subject_id for block in training)),
        "validation_subjects": len(set(block.subject_id for block in validation)),
        "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    write_json(summary_path, summary)
    del model, optimizer, scheduler, training, validation
    gc.collect(); torch.cuda.empty_cache()
    return summary, validation_frame


def train_temporal_refit(
    blocks: list[Any], fold: int, seed: int, selection_dir: Path,
    output_dir: Path, config: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "mono_mstcnpp_final.pt"
    summary_path = output_dir / "refit_summary.json"
    if checkpoint.exists() and summary_path.exists():
        return checkpoint, json.loads(summary_path.read_text(encoding="utf-8"))
    selection = json.loads((selection_dir / "selection_summary.json").read_text(encoding="utf-8"))
    history = pd.read_csv(selection_dir / "selection_history.csv").set_index("epoch")
    locked_epoch = int(selection["best_epoch"])
    lr_path = history.loc[range(1, locked_epoch + 1), "learning_rate_used"].to_numpy(float)
    set_seed(seed)
    model = temporal_model(config).cuda()
    initial_hash = E30.state_sha256(model)
    if initial_hash != selection["initial_state_sha256"]:
        raise RuntimeError("Temporal refit initialization differs from selection")
    optimizer = E30.make_optimizer(model, config)
    statistics = E30.class_statistics(blocks, float(config["training"]["class_weight_maximum"]))
    weights = torch.tensor(statistics["class_weights"], dtype=torch.float32, device="cuda")
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, locked_epoch + 1):
        for group in optimizer.param_groups:
            group["lr"] = float(lr_path[epoch - 1])
        result = E30.train_epoch(model, blocks, optimizer, weights, config, epoch, seed)
        rows.append({
            "outer_fold": fold, "epoch": epoch, "learning_rate_used": lr_path[epoch - 1],
            "train_loss": result["loss"], "train_classification_loss": result["classification_loss"],
            "train_smoothing_loss": result["smoothing_loss"], "train_seconds": result["seconds"],
        })
        pd.DataFrame(rows).to_csv(output_dir / "refit_history.csv", index=False)
        print(f"[mono+mst fold {fold} refit] epoch={epoch:03d}/{locked_epoch:03d} loss={result['loss']:.4f}", flush=True)
    E30.save_checkpoint(checkpoint, {
        "outer_fold": fold, "locked_epoch": locked_epoch,
        "model_state": model.state_dict(), "initial_state_sha256": initial_hash,
    })
    summary = {
        "status": "PASS", "locked_epoch": locked_epoch, "full_outer_refit": True,
        "checkpoint_sha256": sha256_file(checkpoint), "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    write_json(summary_path, summary)
    del model, optimizer
    gc.collect(); torch.cuda.empty_cache()
    return checkpoint, summary


def infer_temporal(checkpoint: Path, blocks: list[Any], config: dict[str, Any]) -> pd.DataFrame:
    model = temporal_model(config).cuda()
    payload = torch.load(checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(payload["model_state"], strict=True)
    frame, _ = E30.infer_blocks(model, blocks, config)
    frame["subject_id"] = frame["subject_id"].astype(str)
    del model
    gc.collect(); torch.cuda.empty_cache()
    return frame.sort_values(KEYS).reset_index(drop=True)


def gate_loss_gradient(gate: np.ndarray, harnet: np.ndarray, expert: np.ndarray,
                       labels: np.ndarray, subjects: np.ndarray) -> tuple[float, np.ndarray]:
    weights = np.zeros(len(labels), dtype=np.float64)
    for subject in np.unique(subjects):
        subject_mask = subjects == subject
        for class_id in np.unique(labels[subject_mask]):
            mask = subject_mask & (labels == class_id)
            weights[mask] = 1.0 / mask.sum()
    weights /= weights.mean()
    mixed = np.maximum(harnet + gate[0] * (expert - harnet), 1e-12)
    true = mixed[np.arange(len(labels)), labels]
    difference = expert - harnet
    loss = float(np.sum(weights * -np.log(true)) / weights.sum() + GATE_PENALTY * gate[0] ** 2)
    gradient = -difference[np.arange(len(labels)), labels] / true
    return loss, np.asarray([np.sum(weights * gradient) / weights.sum() + 2 * GATE_PENALTY * gate[0]])


def fit_global_gate(harnet: pd.DataFrame, expert: pd.DataFrame) -> dict[str, Any]:
    h, e = align_probabilities(harnet, expert, require_truth=False)
    truth_mismatches = int(np.sum(h["y_true"].to_numpy(int) != e["y_true"].to_numpy(int)))
    labels = e["y_true"].to_numpy(int)
    result = minimize(
        lambda gate: gate_loss_gradient(gate, h[PROBABILITY_COLUMNS].to_numpy(float),
                                        e[PROBABILITY_COLUMNS].to_numpy(float), labels,
                                        h["subject_id"].to_numpy(str)),
        np.zeros(1), method="L-BFGS-B", jac=True, bounds=[(0.0, 1.0)],
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9, "maxls": 50},
    )
    if not result.success:
        raise RuntimeError(f"Gate optimization failed: {result.message}")
    return {"weight_mono": float(result.x[0]), "objective": float(result.fun),
            "iterations": int(result.nit), "success": True,
            "canonical_truth_source": "50-Hz timeline via Mono adapter",
            "legacy_harnet_selection_truth_mismatches": truth_mismatches}


def align_probabilities(
    left: pd.DataFrame, right: pd.DataFrame, require_truth: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = left.copy(); right = right.copy()
    left["subject_id"] = left["subject_id"].astype(str); right["subject_id"] = right["subject_id"].astype(str)
    left = left.sort_values(KEYS).reset_index(drop=True); right = right.sort_values(KEYS).reset_index(drop=True)
    if not left[KEYS].equals(right[KEYS]):
        raise RuntimeError("Expert probability tables are not on identical support")
    if require_truth and not np.array_equal(left["y_true"].to_numpy(int), right["y_true"].to_numpy(int)):
        raise RuntimeError("Expert probability tables disagree on canonical truth")
    return left, right


def fused_frame(harnet: pd.DataFrame, expert: pd.DataFrame, weight: float, model_name: str) -> pd.DataFrame:
    h, e = align_probabilities(harnet, expert)
    probabilities = (1.0 - weight) * h[PROBABILITY_COLUMNS].to_numpy(float) + weight * e[PROBABILITY_COLUMNS].to_numpy(float)
    probabilities /= probabilities.sum(1, keepdims=True)
    output = h.copy()
    output[PROBABILITY_COLUMNS] = probabilities.astype(np.float32)
    output["y_pred"] = probabilities.argmax(1)
    output["model"] = model_name
    return output


def harnet_selection_frame(fold: int, config: dict[str, Any]) -> pd.DataFrame:
    manifest, annotation = E30.selection_paths(config, fold)
    blocks = E30.load_feature_blocks(manifest, annotation, 4, allowed_subsets={"Validation"})
    model = E30.model_from_config(config).cuda()
    checkpoint = torch.load(H_MST_ROOT / f"outer_fold_{fold}" / "selection" / "selection_best.pt",
                            map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    frame, _ = E30.infer_blocks(model, blocks, config)
    frame["subject_id"] = frame["subject_id"].astype(str)
    del model, blocks
    gc.collect(); torch.cuda.empty_cache()
    return frame.sort_values(KEYS).reset_index(drop=True)


def run_fold(fold: int, runtime: dict[str, Any]) -> None:
    fold_dir = OUTPUT / f"outer_fold_{fold}"
    if (fold_dir / "_COMPLETE").exists():
        print(f"[fold {fold}] already complete", flush=True)
        return
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed = BASE_SEED + fold * 1000
    set_seed(seed)
    split = json.loads((SPLIT_ROOT / f"outer_fold_{fold}" / "subject_split.json").read_text(encoding="utf-8"))
    inner_train = [str(value) for value in split["train_subjects"]]
    inner_validation = [str(value) for value in split["validation_subjects"]]
    outer_test = [str(value) for value in split["outer_test_subjects"]]
    outer_development = sorted(set(inner_train) | set(inner_validation), key=int)
    if set(outer_development) & set(outer_test):
        raise RuntimeError("Outer test overlaps development")
    write_json(fold_dir / "run_state.json", {"status": "RUNNING", "stage": "mono_selection", "outer_test_accessed": False})

    selection_dir = fold_dir / "mono_selection"
    selection_dir.mkdir(exist_ok=True)
    E37.OUTPUT = selection_dir
    E37.SEED = seed
    selection_records, selection_cache = E37.build_development_cache(inner_train, inner_validation)
    E37.CLASS_WEIGHTS = class_weights(selection_records, "train")
    train_loader, validation_loader = loaders(selection_records, seed)
    set_seed(seed)
    head_state = deepcopy(E37.ToddlerTokenHead().state_dict())
    mono_training_summary_path = selection_dir / "pretrained" / "training_summary.json"
    if mono_training_summary_path.exists() and (selection_dir / "pretrained" / "best_checkpoint.pt").exists():
        mono_selection_summary = json.loads(mono_training_summary_path.read_text(encoding="utf-8"))
    else:
        mono_selection_summary = E37.train_arm(
            "pretrained", selection_records, train_loader, validation_loader, head_state, torch.device("cuda:0")
        )
    write_json(selection_dir / "selection_cache_summary.json", selection_cache)
    selection_model = load_mono_model(selection_dir / "pretrained" / "best_checkpoint.pt")
    train_probability, train_embedding = infer_mono(selection_model, selection_records, "train", True)
    val_probability, val_embedding = infer_mono(selection_model, selection_records, "validation", True)
    mono_selection_frame = mono_frame(val_probability, selection_records)

    if train_embedding is None or val_embedding is None:
        raise RuntimeError("Selection embedding extraction failed")
    selection_embeddings = {**train_embedding, **val_embedding}
    selection_blocks = mono_feature_blocks(selection_embeddings, selection_records, {"train": "Training", "validation": "Validation"})
    config = temporal_config()
    temporal_selection_dir = fold_dir / "mono_mstcnpp_selection"
    temporal_selection_summary, mono_temporal_selection_frame = train_temporal_selection(
        selection_blocks, fold, seed + 55, temporal_selection_dir, config
    )
    h_selection = harnet_selection_frame(fold, yaml.safe_load(H_CONFIG.read_text(encoding="utf-8")))
    h_selection.to_csv(fold_dir / "harnet_mstcnpp_inner_validation.csv", index=False)
    mono_selection_frame.to_csv(fold_dir / "monoselfpab_inner_validation.csv", index=False)
    mono_temporal_selection_frame.to_csv(fold_dir / "mono_mstcnpp_inner_validation.csv", index=False)
    standalone_gate = fit_global_gate(h_selection, mono_selection_frame)
    temporal_gate = fit_global_gate(h_selection, mono_temporal_selection_frame)
    gates = {"standalone_mono": standalone_gate, "mono_mstcnpp": temporal_gate}
    write_json(fold_dir / "gate_weights_locked_before_test.json", gates)
    del selection_model, train_probability, train_embedding, val_embedding, selection_embeddings, selection_blocks
    del train_loader, validation_loader
    gc.collect(); torch.cuda.empty_cache()

    write_json(fold_dir / "run_state.json", {"status": "RUNNING", "stage": "outer_development_refit", "outer_test_accessed": False})
    development_cache_dir = fold_dir / "mono_outer_development_cache"
    development_cache_dir.mkdir(exist_ok=True)
    E37.OUTPUT = development_cache_dir
    development_records, development_cache = E37.build_development_cache(outer_development, [])
    mono_refit_dir = fold_dir / "mono_refit"
    mono_checkpoint, mono_refit_summary = train_mono_refit(
        development_records, seed, head_state, selection_dir, mono_refit_dir
    )
    refit_model = load_mono_model(mono_checkpoint)
    _, development_embeddings = infer_mono(refit_model, development_records, "train", True)
    if development_embeddings is None:
        raise RuntimeError("Development embedding extraction failed")
    development_blocks = mono_feature_blocks(development_embeddings, development_records, {"train": "Training"})
    temporal_refit_dir = fold_dir / "mono_mstcnpp_refit"
    temporal_checkpoint, temporal_refit_summary = train_temporal_refit(
        development_blocks, fold, seed + 55, temporal_selection_dir, temporal_refit_dir, config
    )
    checkpoint_boundary = {
        "mono_checkpoint": str(mono_checkpoint), "mono_checkpoint_sha256": sha256_file(mono_checkpoint),
        "temporal_checkpoint": str(temporal_checkpoint), "temporal_checkpoint_sha256": sha256_file(temporal_checkpoint),
        "gates_path": str(fold_dir / "gate_weights_locked_before_test.json"),
        "gates_sha256": sha256_file(fold_dir / "gate_weights_locked_before_test.json"),
        "outer_test_opened": False,
    }
    write_json(fold_dir / "checkpoint_boundary_before_test.json", checkpoint_boundary)
    del development_embeddings, development_blocks, development_records
    gc.collect(); torch.cuda.empty_cache()

    write_json(fold_dir / "run_state.json", {"status": "RUNNING", "stage": "sealed_outer_test", "outer_test_accessed": True})
    test_cache_dir = fold_dir / "mono_outer_test_cache"
    test_cache_dir.mkdir(exist_ok=True)
    E37.OUTPUT = test_cache_dir
    test_records, test_cache = E37.build_development_cache([], outer_test)
    test_probability, test_embeddings = infer_mono(refit_model, test_records, "validation", True)
    standalone_test = mono_frame(test_probability, test_records)
    if test_embeddings is None:
        raise RuntimeError("Test embedding extraction failed")
    test_blocks = mono_feature_blocks(test_embeddings, test_records, {"validation": "Test"})
    temporal_test = infer_temporal(temporal_checkpoint, test_blocks, config)
    h_test = pd.read_csv(H_MST_ROOT / f"outer_fold_{fold}" / "oof_predictions.csv", dtype={"subject_id": str})
    h_test = h_test.sort_values(KEYS).reset_index(drop=True)
    standalone_reference = fused_frame(h_test, standalone_test, 1.0, "MonoSelfPAB")
    temporal_reference = fused_frame(h_test, temporal_test, 1.0, "MonoSelfPAB+MS-TCN++")
    standalone_fused = fused_frame(
        h_test, standalone_test, standalone_gate["weight_mono"], "HARNet5+MS-TCN+++MonoSelfPAB_global_gate"
    )
    temporal_fused = fused_frame(
        h_test, temporal_test, temporal_gate["weight_mono"], "HARNet5+MS-TCN+++MonoSelfPAB+MS-TCN++_global_gate"
    )
    outputs = {
        "harnet_mstcnpp": h_test,
        "monoselfpab": standalone_reference,
        "mono_mstcnpp": temporal_reference,
        "ensemble_standalone": standalone_fused,
        "ensemble_temporal": temporal_fused,
    }
    for name, frame in outputs.items():
        frame.to_csv(fold_dir / f"{name}_oof.csv", index=False)
    summary = {
        "status": "PASS", "outer_fold": fold, "seed": seed,
        "subjects": {"inner_train": inner_train, "inner_validation": inner_validation, "outer_test": outer_test},
        "selection_cache": selection_cache, "development_cache": development_cache, "test_cache": test_cache,
        "mono_selection": mono_selection_summary, "temporal_selection": temporal_selection_summary,
        "mono_refit": mono_refit_summary, "temporal_refit": temporal_refit_summary,
        "gates": gates, "test_opened_after_both_checkpoints_and_gate_lock": True,
        "rows": {name: len(frame) for name, frame in outputs.items()},
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(fold_dir / "fold_summary.json", summary)
    write_json(fold_dir / "run_state.json", {"status": "COMPLETE", "stage": "complete", "outer_test_accessed": True})
    (fold_dir / "_COMPLETE").write_text("PASS\n", encoding="utf-8")
    del refit_model, test_embeddings, test_blocks, test_records, outputs
    gc.collect(); torch.cuda.empty_cache()
    print(json.dumps({"fold": fold, "gates": gates, "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


def boundary_metrics(frame: pd.DataFrame) -> dict[str, float]:
    ordered = frame.sort_values(["subject_id", "block_id", "center_sample_50hz"]).reset_index(drop=True)
    truth = ordered["y_true"].to_numpy(int); prediction = ordered["y_pred"].to_numpy(int)
    block_values = ordered["block_id"].astype(str).to_numpy()
    starts = np.r_[0, np.flatnonzero(block_values[1:] != block_values[:-1]) + 1]
    stops = np.r_[starts[1:], len(ordered)]
    bounds = list(zip(starts.tolist(), stops.tolist()))
    true_segments = E37.run_length_segments(truth, bounds)
    pred_segments = E37.run_length_segments(prediction, bounds)
    result: dict[str, float] = {}
    for kind in ("onset", "offset"):
        actual = E37.boundary_events(true_segments, kind, 0.5)
        estimated = E37.boundary_events(pred_segments, kind, 0.5)
        result[f"{kind}_boundary_f1_tolerance_1s"] = float(E37.boundary_f1_counts(actual, estimated, 1.0)[3])
    return result


def summarize_condition(frame: pd.DataFrame, seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    participants = E29.participant_metrics(frame)
    truth = frame["y_true"].to_numpy(int); prediction = frame["y_pred"].to_numpy(int)
    metric_columns = ["frame_macro_f1_present_classes", "frame_balanced_accuracy", "segment_f1_10", "segment_f1_25", "segment_f1_50", "segment_edit_score"]
    summary: dict[str, Any] = {
        "participants": len(participants), "timestamps": len(frame),
        **{column: E29.bootstrap_mean(participants[column].to_numpy(float), seed + index, 10000) for index, column in enumerate(metric_columns)},
        "pooled_accuracy": float(np.mean(truth == prediction)),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "pooled_macro_f1": float(f1_score(truth, prediction, labels=range(5), average="macro", zero_division=0)),
    }
    precision, recall, class_f1, support = precision_recall_fscore_support(truth, prediction, labels=range(5), zero_division=0)
    summary["class_metrics"] = {
        name: {"precision": float(precision[index]), "recall": float(recall[index]),
               "f1": float(class_f1[index]), "support": int(support[index])}
        for index, name in enumerate(CLASS_NAMES)
    }
    duration_errors = []
    for _, group in frame.groupby("subject_id"):
        for class_id in range(5):
            duration_errors.append(abs(int((group["y_true"] == class_id).sum()) - int((group["y_pred"] == class_id).sum())) * 0.5)
    summary["participant_class_duration_mae_seconds"] = float(np.mean(duration_errors))
    summary.update(boundary_metrics(frame))
    return summary, participants


def paired_comparison(base: pd.DataFrame, candidate: pd.DataFrame, seed: int) -> dict[str, Any]:
    merged = base[["subject_id", "frame_macro_f1_present_classes"]].merge(
        candidate[["subject_id", "frame_macro_f1_present_classes"]], on="subject_id", suffixes=("_base", "_candidate"), validate="one_to_one"
    )
    delta = merged["frame_macro_f1_present_classes_candidate"] - merged["frame_macro_f1_present_classes_base"]
    rng = np.random.default_rng(seed)
    draws = delta.to_numpy()[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    return {
        "mean_delta": float(delta.mean()), "bootstrap_95ci_low": float(np.quantile(draws, 0.025)),
        "bootstrap_95ci_high": float(np.quantile(draws, 0.975)),
        "participants_improved": int((delta > 0).sum()), "participants_worse": int((delta < 0).sum()),
    }


def aggregate() -> None:
    conditions = ("harnet_mstcnpp", "monoselfpab", "mono_mstcnpp", "ensemble_standalone", "ensemble_temporal")
    frames: dict[str, pd.DataFrame] = {}
    metrics: dict[str, Any] = {}
    participant_tables: dict[str, pd.DataFrame] = {}
    for condition in conditions:
        parts = [pd.read_csv(OUTPUT / f"outer_fold_{fold}" / f"{condition}_oof.csv", dtype={"subject_id": str}) for fold in range(5)]
        frame = pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        if len(frame) != 112583 or frame["subject_id"].nunique() != 48 or frame.duplicated(KEYS).any():
            raise RuntimeError(f"Invalid OOF support for {condition}")
        frames[condition] = frame
        frame.to_csv(OUTPUT / f"{condition}_fivefold_oof.csv", index=False)
        metrics[condition], participant_tables[condition] = summarize_condition(frame, BASE_SEED + 5500)
    base_keys = frames["harnet_mstcnpp"][KEYS + ["y_true"]]
    if any(not frames[condition][KEYS + ["y_true"]].equals(base_keys) for condition in conditions[1:]):
        raise RuntimeError("Five-fold conditions differ in support or truth")
    participants = pd.concat([
        table.assign(condition=condition) for condition, table in participant_tables.items()
    ], ignore_index=True)
    participants.to_csv(OUTPUT / "participant_metrics.csv", index=False)
    comparisons = {
        condition: paired_comparison(participant_tables["harnet_mstcnpp"], participant_tables[condition], BASE_SEED + 5510 + index)
        for index, condition in enumerate(conditions[1:])
    }
    base_metrics = metrics["harnet_mstcnpp"]
    decisions = {}
    for condition in ("ensemble_standalone", "ensemble_temporal"):
        comparison = comparisons[condition]
        worst_class_delta = min(
            metrics[condition]["class_metrics"][name]["f1"] - base_metrics["class_metrics"][name]["f1"] for name in CLASS_NAMES
        )
        segment_delta = metrics[condition]["segment_f1_50"]["mean"] - base_metrics["segment_f1_50"]["mean"]
        decisions[condition] = {
            "positive_macro_delta": comparison["mean_delta"] > 0,
            "paired_ci_excludes_zero": comparison["bootstrap_95ci_low"] > 0,
            "worst_class_delta": float(worst_class_delta), "class_safeguard": worst_class_delta >= -0.03,
            "segment50_delta": float(segment_delta), "segment_safeguard": segment_delta >= -0.03,
        }
        decisions[condition]["passed"] = bool(all((
            decisions[condition]["positive_macro_delta"], decisions[condition]["paired_ci_excludes_zero"],
            decisions[condition]["class_safeguard"], decisions[condition]["segment_safeguard"],
        )))
    fold_summaries = [json.loads((OUTPUT / f"outer_fold_{fold}" / "fold_summary.json").read_text(encoding="utf-8")) for fold in range(5)]
    summary = {
        "status": "COMPLETE_PENDING_INDEPENDENT_VALIDATION",
        "scope": "post-lock exploratory participant-exclusive five-fold OOF",
        "support": {"participants": 48, "timestamps": 112583, "sampling_hz": 50, "grid_seconds": 0.5},
        "metrics": metrics, "paired_comparisons_vs_harnet_mstcnpp": comparisons,
        "decision_gates": decisions,
        "fold_gate_weights": [{"outer_fold": row["outer_fold"], **row["gates"]} for row in fold_summaries],
        "all_test_access_after_checkpoint_and_gate_lock": all(row["test_opened_after_both_checkpoints_and_gate_lock"] for row in fold_summaries),
        "wall_seconds_sum": float(sum(row["elapsed_seconds"] for row in fold_summaries)),
        "source_hashes": {
            "prelaunch_spec": sha256_file(SPEC),
            "harnet_mstcnpp_oof": sha256_file(H_MST_ROOT / "harnet5_mstcnpp_final_oof_predictions.csv"),
        },
    }
    write_json(OUTPUT / "experiment_summary.json", summary)
    (OUTPUT / "FINDINGS.md").write_text(
        "# Experiment 55 — five-fold MonoSelfPAB temporal late ensembles\n\n"
        "Status: **COMPLETE, PENDING INDEPENDENT VALIDATION**\n\n"
        f"HARNet5+MS-TCN++ macro-F1: **{metrics['harnet_mstcnpp']['frame_macro_f1_present_classes']['mean']:.6f}**.\n\n"
        f"Standalone-Mono ensemble: **{metrics['ensemble_standalone']['frame_macro_f1_present_classes']['mean']:.6f}** "
        f"(delta **{comparisons['ensemble_standalone']['mean_delta']:+.6f}**).\n\n"
        f"Mono+MS-TCN++ ensemble: **{metrics['ensemble_temporal']['frame_macro_f1_present_classes']['mean']:.6f}** "
        f"(delta **{comparisons['ensemble_temporal']['mean_delta']:+.6f}**).\n",
        encoding="utf-8",
    )
    write_json(OUTPUT / "run_state.json", {"status": "COMPLETE_PENDING_INDEPENDENT_VALIDATION", "stage": "aggregate", "outer_test_accessed": True})
    print(json.dumps({"metrics": {name: value["frame_macro_f1_present_classes"] for name, value in metrics.items()},
                      "comparisons": comparisons, "decisions": decisions}, indent=2), flush=True)


def preflight(runtime: dict[str, Any]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = temporal_config()
    set_seed(BASE_SEED + 55)
    model = temporal_model(config).cuda().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(torch.zeros(1, 1500, 119, device="cuda"))
    report = {
        "status": "PASS", "runtime": runtime, "input_shape": [1, 1500, 119],
        "output_shape": list(output.shape),
        "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "temporal_radius_tokens": int(model.temporal_radius), "receptive_field_tokens": int(model.receptive_field),
        "all_finite": bool(torch.isfinite(output).all()), "outer_test_accessed": False,
    }
    write_json(OUTPUT / "preflight.json", report)
    print(json.dumps(report, indent=2))


def main() -> None:
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runtime = configure_runtime()
    if args.preflight:
        preflight(runtime)
        return
    if args.aggregate:
        aggregate()
        return
    folds = [args.fold] if args.fold is not None else list(range(5))
    write_json(OUTPUT / "protocol.json", {
        "status": "RUNNING", "authorized": True, "prelaunch_spec_sha256": sha256_file(SPEC),
        "folds": folds, "base_seed": BASE_SEED, "gate_penalty": GATE_PENALTY,
        "runtime": runtime, "outer_test_access_policy": "after Mono and Mono+MS-TCN++ final checkpoints plus gate lock",
    })
    for fold in folds:
        run_fold(int(fold), runtime)
    if args.fold is None:
        aggregate()


if __name__ == "__main__":
    main()
