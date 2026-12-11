"""Experiment 61: four-class (CARRIED/SED/LPA/MVPA) leave-one-participant-out HARNet5.

For each of the 48 children:
  A. Selection: fine-tune HARNet5 from the pinned pretrained checkpoint on inner-training children with
     early stopping on inner-validation children (Experiment-15 recipe). Locks the best epoch and the
     learning-rate trajectory. The held-out child is never loaded.
  B. Refit: restart from the pretrained checkpoint and train on all 47 development children for the
     locked number of epochs, replaying the locked learning-rate trajectory (Experiment-25 recipe).
  C. Test: only after the final checkpoint is saved, load the held-out child and predict every block on
     the global 0.5-s grid (5-s centred windows inside annotated blocks), as in Experiment 25.
  D. Optional caches for the MS-TCN++ LOSO run: final-encoder features for all 48 children and
     selection-encoder features for the inner-training/validation children.

Usage (from the project root, torch2 environment):
  python scripts/61_harnet5_four_class_loso.py --preflight-only
  python scripts/61_harnet5_four_class_loso.py                      # all 48 children, resumable
  python scripts/61_harnet5_four_class_loso.py --children 1001,1002 # subset (e.g. to split across GPUs)
  python scripts/61_harnet5_four_class_loso.py --aggregate-only
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import importlib.util
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.deep_data import load_timelines  # noqa: E402
from toddler_ar.deep_training import (  # noqa: E402
    EarlyStoppingState,
    balanced_class_weights,
    participant_macro_f1,
)
from toddler_ar.harnet import (  # noqa: E402
    HaRNetWindowDataset,
    build_harnet,
    optimizer_parameter_groups,
)


def load_script(name: str, filename: str):
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the exact training/inference loops of Experiments 15 and 25.
transfer = load_script("experiment61_transfer_base", "09_train_harnet10_behavior_transfer.py")


# --------------------------------------------------------------------------------------------- utils
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_upstream(config: dict[str, Any]) -> tuple[Path, Path]:
    root = (PROJECT_ROOT / str(config["upstream"]["root"])).resolve()
    return root, root / str(config["upstream"]["checkpoint"])


def class_names(config: dict[str, Any]) -> tuple[str, ...]:
    names = tuple(config["model"]["class_names"])
    if len(names) != int(config["model"]["classes"]):
        raise ValueError("class_names does not match model.classes")
    return names


# --------------------------------------------------------------------------------------------- splits
def outer_assignment(config: dict[str, Any]) -> dict[str, int]:
    frame = pd.read_csv(PROJECT_ROOT / str(config["data"]["outer_folds_csv"]))
    return {str(s): int(f) for s, f in zip(frame.subject_id, frame.outer_fold)}


def selection_plan(config: dict[str, Any], child: str) -> dict[str, Any]:
    """Return the selection key and inner train/validation subjects for one held-out child."""
    folds = outer_assignment(config)
    if child not in folds:
        raise KeyError(child)
    k = folds[child]
    val_fold = (k + 1) % 5
    scheme = str(config["selection"]["scheme"])
    validation = sorted(s for s, f in folds.items() if f == val_fold)
    if scheme == "per_child":
        key = f"child_{child}"
        train = sorted(s for s, f in folds.items() if f != val_fold and s != child)
    elif scheme == "shared":
        key = f"group_{k}"
        train = sorted(s for s, f in folds.items() if f not in (k, val_fold))
    else:
        raise ValueError(f"Unknown selection scheme {scheme}")
    development = sorted(s for s in folds if s != child)
    if child in train or child in validation or set(train) & set(validation):
        raise AssertionError("Leakage in selection plan")
    if not set(train) | set(validation) <= set(development):
        raise AssertionError("Selection subjects outside development set")
    return {"key": key, "scheme": scheme, "child": child, "child_fold": k, "validation_fold": val_fold,
            "inner_train": train, "inner_validation": validation, "development": development}


def load_blocks(config: dict[str, Any]) -> dict[str, list[tuple[str, int, int]]]:
    pattern = str(PROJECT_ROOT / str(config["data"]["block_annotation_glob"]))
    blocks: dict[str, list[tuple[str, int, int]]] = {}
    files = sorted(glob.glob(pattern))
    if len(files) != 5:
        raise FileNotFoundError(f"Expected 5 block annotation files, found {len(files)}: {pattern}")
    for path in files:
        database = json.loads(Path(path).read_text(encoding="utf-8"))["database"]
        for key, record in database.items():
            blocks.setdefault(str(record["subject_id"]), []).append(
                (key, int(record["source_start_sample"]), int(record["source_end_sample_exclusive"])))
    for records in blocks.values():
        records.sort(key=lambda r: r[1])
    if len(blocks) != 48:
        raise AssertionError(f"Block annotations cover {len(blocks)} subjects, expected 48")
    return blocks


# --------------------------------------------------------------------------------------------- model helpers
def new_model(config: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    upstream_root, checkpoint = resolve_upstream(config)
    return build_harnet(
        arm="pretrained_finetune",
        upstream_root=upstream_root,
        checkpoint=checkpoint,
        expected_checkpoint_sha256=str(config["upstream"]["checkpoint_sha256"]),
        context_seconds=int(config["data"]["context_seconds"]),
        num_classes=int(config["model"]["classes"]),
        adaptive_temporal_pool=bool(config["model"]["adaptive_temporal_pool"]),
    )


def make_optimiser(model: torch.nn.Module, config: dict[str, Any]) -> tuple[torch.optim.Optimizer, list[float]]:
    training = config["training"]
    groups = optimizer_parameter_groups(model, "pretrained_finetune", float(training["encoder_learning_rate"]),
                                        float(training["classifier_learning_rate"]))
    optimiser = torch.optim.AdamW([{"params": g["params"], "lr": g["lr"]} for g in groups],
                                  weight_decay=float(training["weight_decay"]))
    return optimiser, [float(g["lr"]) for g in groups]


def window_dataset(config: dict[str, Any], timelines: dict[str, Any], training_windows: bool) -> HaRNetWindowDataset:
    data = config["data"]
    hz = int(data["model_sampling_hz"])
    context = int(data["context_seconds"])
    hop = (int(round(context * hz * (1 - float(data["training_overlap_fraction"])))) if training_windows
           else int(round(float(data["prediction_grid_seconds"]) * hz)))
    return HaRNetWindowDataset(timelines, sampling_hz=hz, context_seconds=context,
                               num_classes=int(config["model"]["classes"]), hop_samples=hop,
                               common_edge_half_samples=int(round(float(data["common_edge_support_seconds"]) * hz)))


def load_converted(config: dict[str, Any], subjects: list[str]) -> dict[str, Any]:
    source, _ = load_timelines(PROJECT_ROOT / str(config["data"]["timeline_h5"]), tuple(subjects))
    for timeline in source.values():  # four-class timeline: restrict valid samples to codes 0..classes-1
        timeline.valid[:] &= (timeline.behaviour >= 0) & (timeline.behaviour < int(config["model"]["classes"]))
    return transfer.convert_timelines(source, config)


# --------------------------------------------------------------------------------------------- stage A
def run_selection(config: dict[str, Any], plan: dict[str, Any], out: Path, runtime: dict[str, Any]) -> dict[str, Any]:
    sel_dir = out / "selection" / plan["key"]
    summary_path = sel_dir / "selection_summary.json"
    if summary_path.exists():
        return read_json(summary_path)
    sel_dir.mkdir(parents=True, exist_ok=True)
    training = config["training"]
    seed = int(training["seed"]) + (int(plan["child"]) if plan["scheme"] == "per_child" else plan["child_fold"] * 1000)
    set_seed(seed)
    write_json(sel_dir / "subject_split.json", {k: plan[k] for k in ("key", "scheme", "inner_train", "inner_validation")}
               | {"held_out_child_loaded": False})
    started = perf_counter()
    converted = load_converted(config, plan["inner_train"] + plan["inner_validation"])
    train_ds = window_dataset(config, {s: converted[s] for s in plan["inner_train"]}, True)
    val_ds = window_dataset(config, {s: converted[s] for s in plan["inner_validation"]}, False)
    names = class_names(config)
    counts, weights = balanced_class_weights(np.asarray(train_ds.targets), len(names),
                                             float(training["class_weight_minimum"]), float(training["class_weight_maximum"]))
    workers = int(runtime["dataloader_workers"])
    batch = int(training["batch_size"])
    train_loader = transfer.build_loader(train_ds, batch, True, workers, config, seed)
    val_loader = transfer.build_loader(val_ds, batch, False, workers, config, seed + 1)
    set_seed(seed)
    model, model_meta = new_model(config)
    optimiser, base_lrs = make_optimiser(model, config)
    model = model.cuda()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=float(training["scheduler_factor"]), patience=int(training["scheduler_patience"]),
        threshold=float(training["meaningful_macro_f1_delta"]), threshold_mode="abs",
        min_lr=float(training["minimum_learning_rate"]))
    amp = bool(training["automatic_mixed_precision"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    class_weights = torch.tensor(weights, dtype=torch.float32, device="cuda")
    stopping = EarlyStoppingState(patience=int(training["early_stopping_patience"]),
                                  min_delta=float(training["meaningful_macro_f1_delta"]))
    last_ckpt, best_ckpt, history_path = sel_dir / "last_checkpoint.pt", sel_dir / "best_checkpoint.pt", sel_dir / "training_history.csv"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    start_epoch = 1
    if last_ckpt.exists():
        start_epoch, stopping = transfer.restore_checkpoint(last_ckpt, model, optimiser, scheduler, scaler)
    warmup = int(training["warmup_epochs"])
    val_subjects = np.asarray([s for s, _ in val_ds.index])
    stop_reason = "maximum_epochs"
    for epoch in range(start_epoch, int(training["maximum_epochs"]) + 1):
        if epoch <= warmup:
            progress = 1.0 if warmup <= 1 else (epoch - 1) / (warmup - 1)
            fraction = float(training["warmup_start_fraction"]) + (1 - float(training["warmup_start_fraction"])) * progress
            for group, base in zip(optimiser.param_groups, base_lrs):
                group["lr"] = base * fraction
        before = [float(g["lr"]) for g in optimiser.param_groups]
        train_loss, train_s = transfer.train_epoch(model, "pretrained_finetune", train_loader, optimiser, scaler,
                                                   class_weights, config, epoch, seed)
        prob, truth, val_loss, val_s = transfer.infer(model, "pretrained_finetune", val_loader, class_weights, amp)
        score = participant_macro_f1(truth, np.argmax(prob, axis=1), val_subjects)
        count_patience = epoch > warmup
        improved = stopping.update(score, epoch, count_patience)
        if count_patience:
            scheduler.step(score)
        if improved:
            transfer.save_checkpoint(best_ckpt, {"epoch": epoch, "validation_participant_macro_f1": score,
                                                 "model_state": model.state_dict()})
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "validation_participant_macro_f1": score,
                        "learning_rates_before_scheduler": json.dumps(before),
                        "learning_rates_after_scheduler": json.dumps([float(g["lr"]) for g in optimiser.param_groups]),
                        "best_epoch": stopping.best_epoch, "bad_epochs": stopping.bad_epochs,
                        "train_seconds": train_s, "validation_seconds": val_s})
        pd.DataFrame(history).to_csv(history_path, index=False)
        transfer.save_checkpoint(last_ckpt, transfer.checkpoint_payload(epoch, model, optimiser, scheduler, scaler, stopping))
        print(json.dumps({"stage": "selection", "key": plan["key"], "epoch": epoch, "val_f1": round(score, 4),
                          "bad": stopping.bad_epochs, "seconds": round(train_s + val_s, 1)}), flush=True)
        if count_patience and stopping.should_stop:
            stop_reason = "early_stopping"
            break
    locked = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    locked_epoch = int(locked["epoch"])
    hist = pd.DataFrame(history)
    hist = hist[hist.epoch <= locked_epoch].sort_values("epoch")
    if hist.epoch.tolist() != list(range(1, locked_epoch + 1)):
        raise AssertionError("Incomplete LR history up to locked epoch")
    trajectory = [json.loads(t) for t in hist.learning_rates_before_scheduler]
    summary = {"status": "PASS", "completed_utc": utc_now(), **{k: plan[k] for k in ("key", "scheme")},
               "inner_train_children": len(plan["inner_train"]), "inner_validation_children": len(plan["inner_validation"]),
               "training_windows": len(train_ds), "validation_windows": len(val_ds),
               "training_window_class_counts": counts.tolist(), "class_weights": weights.tolist(),
               "locked_epoch": locked_epoch, "locked_validation_participant_macro_f1": float(locked["validation_participant_macro_f1"]),
               "epochs_completed": int(history[-1]["epoch"]), "stop_reason": stop_reason,
               "learning_rate_trajectory": trajectory, "best_checkpoint_sha256": sha256_file(best_ckpt),
               "elapsed_seconds": perf_counter() - started, "model": model_meta}
    if last_ckpt.exists():
        last_ckpt.unlink()  # large optimiser state no longer needed
    if bool(config["cache"]["save_selection_features"]):
        model.load_state_dict(locked["model_state"])
        model.eval()
        write_features(config, model, plan["inner_train"] + plan["inner_validation"], sel_dir / "features",
                       predictions=False)
    write_json(summary_path, summary)
    del model, optimiser, scheduler, scaler, train_loader, val_loader, converted
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# --------------------------------------------------------------------------------------------- stage B
def run_refit(config: dict[str, Any], plan: dict[str, Any], selection: dict[str, Any], child_dir: Path,
              runtime: dict[str, Any]) -> Path:
    final_path = child_dir / "HARNet5_final.pt"
    summary_path = child_dir / "refit_summary.json"
    if final_path.exists() and summary_path.exists() and read_json(summary_path).get("final_checkpoint_sha256") == sha256_file(final_path):
        return final_path
    training = config["training"]
    seed = int(training["seed"]) + int(plan["child"]) + 7
    set_seed(seed)
    started = perf_counter()
    converted = load_converted(config, plan["development"])
    if plan["child"] in converted:
        raise AssertionError("Held-out child loaded during refit")
    dataset = window_dataset(config, converted, True)
    names = class_names(config)
    counts, weights = balanced_class_weights(np.asarray(dataset.targets), len(names),
                                             float(training["class_weight_minimum"]), float(training["class_weight_maximum"]))
    loader = transfer.build_loader(dataset, int(training["batch_size"]), True, int(runtime["dataloader_workers"]), config, seed)
    set_seed(seed)
    model, model_meta = new_model(config)
    optimiser, _ = make_optimiser(model, config)
    model = model.cuda()
    amp = bool(training["automatic_mixed_precision"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    class_weights = torch.tensor(weights, dtype=torch.float32, device="cuda")
    history = []
    for epoch, lrs in enumerate(selection["learning_rate_trajectory"], start=1):
        for group, lr in zip(optimiser.param_groups, lrs):
            group["lr"] = float(lr)
        loss, seconds = transfer.train_epoch(model, "pretrained_finetune", loader, optimiser, scaler, class_weights,
                                             config, epoch, seed)
        history.append({"epoch": epoch, "train_loss": loss, "learning_rates": json.dumps(lrs), "train_seconds": seconds})
        print(json.dumps({"stage": "refit", "child": plan["child"], "epoch": epoch,
                          "locked_epoch": selection["locked_epoch"], "seconds": round(seconds, 1)}), flush=True)
    pd.DataFrame(history).to_csv(child_dir / "refit_history.csv", index=False)
    transfer.save_checkpoint(final_path, {"epoch": selection["locked_epoch"], "model_state": model.state_dict(),
                                          "training_stage": "loso_full_development_refit",
                                          "development_subjects": plan["development"], "held_out_child": plan["child"]})
    write_json(summary_path, {"status": "PASS", "completed_utc": utc_now(), "child": plan["child"],
                              "development_children": len(plan["development"]), "locked_epoch": selection["locked_epoch"],
                              "selection_key": selection["key"], "training_windows": len(dataset),
                              "training_window_class_counts": counts.tolist(), "class_weights": weights.tolist(),
                              "held_out_child_loaded": False, "final_checkpoint_sha256": sha256_file(final_path),
                              "elapsed_seconds": perf_counter() - started, "model": model_meta})
    del model, optimiser, scaler, loader, dataset, converted
    gc.collect()
    torch.cuda.empty_cache()
    return final_path


# --------------------------------------------------------------------------------------------- features / predictions
_BLOCKS: dict[str, list[tuple[str, int, int]]] | None = None


@torch.inference_mode()
def block_outputs(model: torch.nn.Module, acceleration: np.ndarray, first_start: int, window: int, hop: int,
                  batch: int, n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    last = len(acceleration) - window
    starts = np.arange(first_start, last + 1, hop, dtype=np.int64) if last >= first_start else np.empty(0, np.int64)
    if not len(starts):
        return np.empty((0, 512), np.float32), np.empty((0, n_classes), np.float32), starts
    feats, probs = [], []
    for i in range(0, len(starts), batch):
        cur = starts[i:i + batch]
        x = torch.from_numpy(np.ascontiguousarray(np.stack([acceleration[s:s + window].T for s in cur]), dtype=np.float32)).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            pooled = model.temporal_pool(model.feature_extractor(x))
            logits = model.classifier(pooled.flatten(1))
        feats.append(pooled[..., 0].float().cpu().numpy())
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    f, p = np.concatenate(feats), np.concatenate(probs)
    if not (np.isfinite(f).all() and np.isfinite(p).all()):
        raise FloatingPointError("Nonfinite HARNet5 output")
    return f, p, starts


def write_features(config: dict[str, Any], model: torch.nn.Module, subjects: list[str], feature_dir: Path | None,
                   predictions: bool) -> pd.DataFrame:
    """Dense 0.5-s outputs inside every annotated block of the given subjects (Experiment-25 grid)."""
    global _BLOCKS
    if _BLOCKS is None:
        _BLOCKS = load_blocks(config)
    data, names = config["data"], class_names(config)
    window = int(data["context_seconds"]) * int(data["model_sampling_hz"])
    hop = int(round(float(data["prediction_grid_seconds"]) * int(data["model_sampling_hz"])))
    half = window // 2
    purity_half = int(round(float(config["evaluation"]["purity_reference_seconds"]) * 50 / 2))
    dtype = np.float16 if str(config["cache"]["feature_dtype"]) == "float16" else np.float32
    rows = []
    if feature_dir is not None:
        feature_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with h5py.File(PROJECT_ROOT / str(data["timeline_h5"]), "r") as handle:
        for subject in subjects:
            group = handle["W1"][subject]
            if predictions:
                labels = np.asarray(group["y_behavior"][:], dtype=np.int64)
                vmask = np.asarray(group["valid_mask"][:], dtype=bool)
            for key, start, stop in _BLOCKS[subject]:
                acc = np.ascontiguousarray(np.asarray(group["X_raw"][start:stop], dtype=np.float32))
                np.clip(acc, -float(data["clip_g"]), float(data["clip_g"]), out=acc)
                first_centre = ((start + half + hop - 1) // hop) * hop
                feats, probs, starts = block_outputs(model, acc, first_centre - start - half, window, hop,
                                                     int(config["training"]["embedding_batch_size"]), len(names))
                if not len(starts):
                    continue
                centres = start + starts + half
                assert np.all(centres % hop == 0)
                if feature_dir is not None:
                    np.savez(feature_dir / f"{key}.npz", features=feats.astype(dtype), center_sample_50hz=centres)
                if predictions:
                    truth = np.asarray(group["y_behavior"][centres], dtype=np.int64)
                    valid = np.asarray(group["valid_mask"][centres], dtype=bool)
                    if not valid.all() or np.any((truth < 0) | (truth >= len(names))):
                        raise AssertionError(f"Invalid target in block {key}")
                    fine = np.asarray(group["y_orig"][centres], dtype=np.int64)
                    for i, c in enumerate(centres):
                        ref, rv = labels[c - purity_half:c + purity_half], vmask[c - purity_half:c + purity_half]
                        row = {"subject_id": subject, "block_id": key, "center_sample_50hz": int(c),
                               "timestamp_seconds": c / 50.0, "y_true": int(truth[i]), "y_pred": int(np.argmax(probs[i])),
                               "fine_label": int(fine[i]), "window_purity_3s": float(np.mean(ref[rv] == truth[i]))}
                        for j, name in enumerate(names):
                            row[f"prob_{name}"] = float(probs[i, j])
                        rows.append(row)
    return pd.DataFrame(rows)


def run_test(config: dict[str, Any], plan: dict[str, Any], final_path: Path, child_dir: Path) -> pd.DataFrame:
    model, _ = new_model(config)
    stored = torch.load(final_path, map_location="cpu", weights_only=False)
    if stored.get("training_stage") != "loso_full_development_refit" or stored.get("held_out_child") != plan["child"]:
        raise AssertionError("Wrong final checkpoint")
    model.load_state_dict(stored["model_state"], strict=True)
    model = model.cuda().eval()
    cache = config["cache"]
    # The held-out child's signal and labels are read for the first time here.
    pred = write_features(config, model, [plan["child"]], child_dir / "features_final", predictions=True)
    if bool(cache["save_final_development_features"]):
        write_features(config, model, plan["development"], child_dir / "features_final", predictions=False)
    pred.to_csv(child_dir / "predictions_held_out_child.csv", index=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pred


# --------------------------------------------------------------------------------------------- aggregation
def aggregate(config: dict[str, Any], out: Path) -> None:
    names = class_names(config)
    files = sorted(out.glob("children/child_*/predictions_held_out_child.csv"))
    if not files:
        print("No completed children yet")
        return
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for subject, g in pred.groupby("subject_id"):
        t, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        present = np.unique(t)
        f1 = []
        for k in present:
            tp = np.sum((t == k) & (p == k)); fp = np.sum((t != k) & (p == k)); fn = np.sum((t == k) & (p != k))
            f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        row = {"subject_id": subject, "timestamps": len(g), "macro_f1": float(np.mean(f1))}
        for k, name in enumerate(names):
            row[f"abs_err_min_{name}"] = abs(int(np.sum(p == k)) - int(np.sum(t == k))) * 0.5 / 60
        row["macro_mae_min"] = float(np.mean([row[f"abs_err_min_{n}"] for n in names]))
        rows.append(row)
    pm = pd.DataFrame(rows)
    pred.to_csv(out / "harnet5_loso_oof_predictions.csv", index=False)
    pm.to_csv(out / "participant_metrics_quick.csv", index=False)
    summary = {"children_complete": int(pm.subject_id.nunique()), "timestamps": int(len(pred)),
               "participant_macro_f1_mean": float(pm.macro_f1.mean()), "macro_mae_min_mean": float(pm.macro_mae_min.mean()),
               **{f"mae_min_{n}": float(pm[f"abs_err_min_{n}"].mean()) for n in names},
               "note": "Quick summary only; full analysis and validation are done separately."}
    write_json(out / "aggregate_summary.json", summary)
    print(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------------------------- main
def preflight(config: dict[str, Any], children: list[str]) -> None:
    upstream_root, checkpoint = resolve_upstream(config)
    if not (upstream_root / "sslearning" / "models" / "accNet.py").exists():
        raise FileNotFoundError(f"HARNet upstream source not found: {upstream_root}")
    if sha256_file(checkpoint) != str(config["upstream"]["checkpoint_sha256"]):
        raise AssertionError("Pretrained checkpoint hash mismatch")
    blocks = load_blocks(config)
    with h5py.File(PROJECT_ROOT / str(config["data"]["timeline_h5"]), "r") as handle:
        subjects = set(handle["W1"].keys())
        codes = np.unique(np.concatenate([handle["W1"][s]["y_behavior"][:] for s in sorted(subjects)]))
    if subjects != set(outer_assignment(config)) or set(blocks) != subjects:
        raise AssertionError("Subjects differ between timeline, folds and block annotations")
    if not set(codes.tolist()) <= {-1, 0, 1, 2, 3}:
        raise AssertionError(f"Unexpected label codes {codes}")
    plans = [selection_plan(config, c) for c in children]
    keys = sorted({p["key"] for p in plans})
    print(json.dumps({"status": "PASS", "children": len(children), "selection_runs": len(keys),
                      "scheme": config["selection"]["scheme"], "label_codes": codes.tolist(),
                      "example_plan": {k: (len(v) if isinstance(v, list) else v) for k, v in plans[0].items()}}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "61_harnet5_four_class_loso.yaml")
    parser.add_argument("--children", type=str, default=None, help="comma-separated subject IDs (default: all 48)")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = PROJECT_ROOT / str(config["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    children = sorted(outer_assignment(config), key=int)
    if args.children:
        children = [c.strip() for c in args.children.split(",") if c.strip()]
    if args.aggregate_only:
        aggregate(config, out)
        return
    preflight(config, children)
    if args.preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    shutil.copy2(args.config, out / "config_snapshot.yaml")
    runtime = transfer.configure_runtime(int(config["training"]["seed"]), int(config["compute"]["dataloader_workers"]))
    write_json(out / "environment.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
                                          "gpu": torch.cuda.get_device_name(0), "python": sys.version, **runtime})
    for child in children:
        child_dir = out / "children" / f"child_{child}"
        if (child_dir / "_COMPLETE").exists():
            print(json.dumps({"child": child, "status": "already complete"}), flush=True)
            continue
        child_dir.mkdir(parents=True, exist_ok=True)
        t0 = perf_counter()
        plan = selection_plan(config, child)
        selection = run_selection(config, plan, out, runtime)
        final_path = run_refit(config, plan, selection, child_dir, runtime)
        pred = run_test(config, plan, final_path, child_dir)
        write_json(child_dir / "child_summary.json", {"child": child, "selection_key": plan["key"],
                                                       "locked_epoch": selection["locked_epoch"], "test_timestamps": len(pred),
                                                       "seconds": perf_counter() - t0, "completed_utc": utc_now()})
        (child_dir / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
        print(json.dumps({"child": child, "status": "complete", "minutes": round((perf_counter() - t0) / 60, 1)}), flush=True)
    aggregate(config, out)


if __name__ == "__main__":
    main()
