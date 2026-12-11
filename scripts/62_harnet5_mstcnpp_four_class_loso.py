"""Experiment 62: four-class (CARRIED/SED/LPA/MVPA) leave-one-participant-out HARNet5 + MS-TCN++.

Uses the HARNet5 feature caches written by Experiment 61 and the unchanged Experiment-56 MS-TCN++ recipe
(model, loss, optimiser, early stopping, refit by replaying the locked epoch count and LR trajectory).

For every held-out child c (outer fold k, selection key group_k when scheme = shared):
  A. Selection (once per key): MS-TCN++ trained on the inner-training children's selection-encoder features
     (61/selection/<key>/features) with early stopping on inner-validation participant macro-F1.
  B. Refit: restart from the identical initialisation and train on the 47 development children's
     final-encoder features (61/children/child_c/features_final, encoder never saw c) for the locked epochs.
  C. Test: only after the final checkpoint is saved, load child c's features and predict every block.
     Raw argmax, no post-processing. Grid must equal the Experiment-61 held-out-child grid exactly.

Usage (project root, tf-torch2):
  python scripts/62_harnet5_mstcnpp_four_class_loso.py --preflight-only
  python scripts/62_harnet5_mstcnpp_four_class_loso.py              # all 48 children, resumable
  python scripts/62_harnet5_mstcnpp_four_class_loso.py --aggregate-only
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


E30 = load_module("experiment30_for_62", PROJECT / "scripts" / "30_harnet5_mstcnpp_final.py")
from toddler_ar.deep_training import EarlyStoppingState  # noqa: E402  (src on path via E30)

CONFIG_DEFAULT = PROJECT / "configs" / "62_harnet5_mstcnpp_four_class_loso.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- data
class Loader:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.root = PROJECT / str(config["data"]["harnet5_loso_root"])
        self.h5 = h5py.File(PROJECT / str(config["data"]["timeline_h5"]), "r")
        self.classes = int(config["model"]["classes"])
        self._labels: dict[str, np.ndarray] = {}

    def labels(self, subject: str) -> np.ndarray:
        if subject not in self._labels:
            self._labels[subject] = np.asarray(self.h5["W1"][subject]["y_behavior"][:], dtype=np.int64)
        return self._labels[subject]

    def blocks(self, directory: Path, subjects: set[str], workers: int) -> list[Any]:
        files = sorted(p for p in directory.glob("subject_*.npz") if p.name.split("_")[1] in subjects)
        for subject in subjects:  # warm label cache in the main thread (h5py is not thread-safe)
            self.labels(subject)

        def load(path: Path) -> Any:
            subject = path.name.split("_")[1]
            with np.load(path) as z:
                feats = np.ascontiguousarray(z["features"], dtype=np.float32)
                centres = np.asarray(z["center_sample_50hz"], dtype=np.int64)
            if feats.shape != (len(centres), int(self.config["data"]["feature_dimension"])):
                raise AssertionError(f"Bad feature shape {feats.shape} in {path}")
            if len(centres) > 1 and np.any(np.diff(centres) != int(self.config["data"]["feature_stride_samples"])):
                raise AssertionError(f"Non-uniform feature grid in {path}")
            y = self._labels[subject][centres]
            if np.any((y < 0) | (y >= self.classes)):
                raise AssertionError(f"Invalid labels in {path}")
            return E30.FeatureBlock(key=path.stem, subject_id=subject, subset="", features=feats,
                                    centers_50hz=centres, labels=y)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            out = list(pool.map(load, files))
        if {b.subject_id for b in out} != subjects:
            missing = subjects - {b.subject_id for b in out}
            raise AssertionError(f"Feature cache {directory} lacks subjects {sorted(missing)}")
        return out


def class_statistics(blocks: list[Any], classes: int, maximum: float) -> dict[str, Any]:
    """Experiment-30 square-root inverse-frequency weights, generalised from 5 to `classes`."""
    counts = np.zeros(classes, dtype=np.int64)
    for block in blocks:
        counts += np.bincount(block.labels, minlength=classes)[:classes]
    if np.any(counts == 0):
        raise AssertionError(f"Training blocks lack a class: {counts.tolist()}")
    weights = np.sqrt(counts.sum() / (float(classes) * counts.astype(np.float64)))
    weights /= weights.mean()
    weights = np.clip(weights, 1.0 / maximum, maximum)
    weights /= weights.mean()
    return {"class_counts": counts.tolist(), "class_weights": weights.astype(np.float32).tolist()}


def outer_folds(config: dict[str, Any]) -> dict[str, int]:
    frame = pd.read_csv(PROJECT / str(config["data"]["outer_folds_csv"]))
    return {str(s): int(f) for s, f in zip(frame.subject_id, frame.outer_fold)}


def plan_for(config: dict[str, Any], child: str) -> dict[str, Any]:
    folds = outer_folds(config)
    k = folds[child]
    scheme = str(config["selection"]["scheme"])
    key = f"group_{k}" if scheme == "shared" else f"child_{child}"
    split = read_json(PROJECT / str(config["data"]["harnet5_loso_root"]) / "selection" / key / "subject_split.json")
    train, val = [str(s) for s in split["inner_train"]], [str(s) for s in split["inner_validation"]]
    development = sorted((s for s in folds if s != child), key=int)
    if child in train or child in val or set(train) & set(val) or not set(train) | set(val) <= set(development):
        raise AssertionError(f"Leakage in plan for child {child}")
    return {"child": child, "fold": k, "key": key, "inner_train": train, "inner_validation": val,
            "development": development, "seed": int(config["training"]["seed"]) + k * 1000}


# --------------------------------------------------------------------------------------------- stages
def new_model(config: dict[str, Any]) -> Any:
    values = {k: v for k, v in config["model"].items() if k not in ("name", "role", "class_names")}
    model = E30.BehaviorMSTCNPP(**values)
    E30.validate_model(model, config)
    return model


def selection_stage(config: dict[str, Any], plan: dict[str, Any], out: Path, data: Loader, workers: int) -> dict[str, Any]:
    sel_dir = out / "selection" / plan["key"]
    summary_path = sel_dir / "selection_summary.json"
    if summary_path.exists():
        return read_json(summary_path)
    sel_dir.mkdir(parents=True, exist_ok=True)
    training = config["training"]
    seed = plan["seed"]
    E30.set_seed(seed)
    feat_dir = data.root / "selection" / plan["key"] / "features"
    train_blocks = data.blocks(feat_dir, set(plan["inner_train"]), workers)
    val_blocks = data.blocks(feat_dir, set(plan["inner_validation"]), workers)
    stats = class_statistics(train_blocks, data.classes, float(training["class_weight_maximum"]))
    E30.write_json(sel_dir / "preparation_summary.json", {
        "key": plan["key"], "inner_train_children": len(plan["inner_train"]),
        "inner_validation_children": len(plan["inner_validation"]), "held_out_children_not_loaded": True,
        "training_blocks": len(train_blocks), "validation_blocks": len(val_blocks),
        "training_tokens": int(sum(len(b.labels) for b in train_blocks)),
        "validation_tokens": int(sum(len(b.labels) for b in val_blocks)), **stats})
    model = new_model(config).cuda()
    initial_hash = E30.state_sha256(model)
    optimiser = E30.make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=float(training["scheduler_factor"]), patience=int(training["scheduler_patience"]),
        threshold=float(training["meaningful_macro_f1_delta"]), threshold_mode="abs",
        min_lr=float(training["minimum_learning_rate"]))
    stopping = EarlyStoppingState(patience=int(training["early_stopping_patience"]),
                                  min_delta=float(training["meaningful_macro_f1_delta"]))
    history_path, last_path, best_path = sel_dir / "selection_history.csv", sel_dir / "selection_last.pt", sel_dir / "selection_best.pt"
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
        if "torch_rng_state" in payload:
            torch.set_rng_state(payload["torch_rng_state"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_state"]])
    weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device="cuda")
    warmup = int(training["warmup_epochs"])
    started = perf_counter()
    stop_reason = "maximum_epochs"
    for epoch in range(start_epoch, int(training["maximum_epochs"]) + 1):
        if epoch <= warmup:
            lr = E30.warmup_lr(epoch, warmup, float(training["learning_rate"]), float(training["warmup_start_fraction"]))
            for group in optimiser.param_groups:
                group["lr"] = lr
        lr_used = float(optimiser.param_groups[0]["lr"])
        result = E30.train_epoch(model, train_blocks, optimiser, weights, config, epoch, seed)
        frame, val_seconds = E30.infer_blocks(model, val_blocks, config)
        score = E30.participant_macro_f1(frame)
        count_patience = epoch > warmup
        improved = stopping.update(score, epoch, count_patience)
        if count_patience:
            scheduler.step(score)
        if improved:
            E30.save_checkpoint(best_path, {"epoch": epoch, "validation_participant_macro_f1": score,
                                            "model_state": model.state_dict(), "initial_state_sha256": initial_hash})
        history.append({"key": plan["key"], "epoch": epoch, "learning_rate_used": lr_used,
                        "learning_rate_after_scheduler": float(optimiser.param_groups[0]["lr"]),
                        "train_loss": result["loss"], "validation_participant_macro_f1": score,
                        "meaningful_improvement": improved, "bad_epochs": stopping.bad_epochs,
                        "best_epoch": stopping.best_epoch, "train_seconds": result["seconds"],
                        "validation_seconds": val_seconds})
        pd.DataFrame(history).to_csv(history_path, index=False)
        E30.save_checkpoint(last_path, {"epoch": epoch, "model_state": model.state_dict(),
                                        "optimizer_state": optimiser.state_dict(),
                                        "scheduler_state": scheduler.state_dict(),
                                        "torch_rng_state": torch.get_rng_state(),
                                        "cuda_rng_state": torch.cuda.get_rng_state_all(),
                                        "stopping": {"best_score": stopping.best_score, "best_epoch": stopping.best_epoch,
                                                     "bad_epochs": stopping.bad_epochs}})
        print(json.dumps({"stage": "selection", "key": plan["key"], "epoch": epoch, "val_f1": round(score, 4),
                          "bad": stopping.bad_epochs, "seconds": round(result["seconds"] + val_seconds, 1)}), flush=True)
        if count_patience and stopping.should_stop:
            stop_reason = "early_stopping"
            break
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    locked = int(best["epoch"])
    hist = pd.DataFrame(history).set_index("epoch")
    summary = {"status": "PASS", "completed_utc": utc_now(), "key": plan["key"], "locked_epoch": locked,
               "locked_validation_participant_macro_f1": float(best["validation_participant_macro_f1"]),
               "epochs_completed": int(history[-1]["epoch"]), "stop_reason": stop_reason,
               "learning_rate_trajectory": hist.loc[list(range(1, locked + 1)), "learning_rate_used"].astype(float).tolist(),
               "initial_state_sha256": initial_hash, "seed": seed, "elapsed_seconds": perf_counter() - started,
               "held_out_children_loaded": False}
    E30.write_json(summary_path, summary)
    if last_path.exists():
        last_path.unlink()
    del model, optimiser, scheduler, train_blocks, val_blocks
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def refit_and_test(config: dict[str, Any], plan: dict[str, Any], selection: dict[str, Any], out: Path,
                   data: Loader, workers: int) -> pd.DataFrame:
    child_dir = out / "children" / f"child_{plan['child']}"
    child_dir.mkdir(parents=True, exist_ok=True)
    pred_path = child_dir / "predictions_held_out_child.csv"
    if (child_dir / "_COMPLETE").exists() and pred_path.exists():
        return pd.read_csv(pred_path)
    training = config["training"]
    started = perf_counter()
    E30.set_seed(plan["seed"])
    model = new_model(config).cuda()
    initial_hash = E30.state_sha256(model)
    if initial_hash != selection["initial_state_sha256"]:
        raise AssertionError("Refit initialisation differs from selection initialisation")
    optimiser = E30.make_optimizer(model, config)
    feat_dir = data.root / "children" / f"child_{plan['child']}" / "features_final"
    dev_blocks = data.blocks(feat_dir, set(plan["development"]), workers)
    if any(b.subject_id == plan["child"] for b in dev_blocks):
        raise AssertionError("Held-out child in refit data")
    stats = class_statistics(dev_blocks, data.classes, float(training["class_weight_maximum"]))
    weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device="cuda")
    final_path = child_dir / "mstcnpp_final.pt"
    lr_path = selection["learning_rate_trajectory"]
    history = []
    for epoch in range(1, int(selection["locked_epoch"]) + 1):
        for group in optimiser.param_groups:
            group["lr"] = float(lr_path[epoch - 1])
        result = E30.train_epoch(model, dev_blocks, optimiser, weights, config, epoch, plan["seed"])
        history.append({"epoch": epoch, "learning_rate_used": lr_path[epoch - 1], "train_loss": result["loss"],
                        "train_seconds": result["seconds"]})
    pd.DataFrame(history).to_csv(child_dir / "refit_history.csv", index=False)
    E30.save_checkpoint(final_path, {"child": plan["child"], "locked_epoch": selection["locked_epoch"],
                                     "model_state": model.state_dict(), "initial_state_sha256": initial_hash,
                                     "development_children": plan["development"]})
    checkpoint_hash = E30.sha256_file(final_path)
    del dev_blocks
    # ---- the held-out child's features and labels are opened only below this line ----
    test_blocks = data.blocks(feat_dir, {plan["child"]}, workers)
    raw, inference_seconds = E30.infer_blocks(model, test_blocks, config)
    names = list(config["model"]["class_names"])
    raw = raw.rename(columns={f"prob_class_{i}": f"prob_{n}" for i, n in enumerate(names)})
    reference = pd.read_csv(data.root / "children" / f"child_{plan['child']}" / "predictions_held_out_child.csv")
    merged = reference[["subject_id", "block_id", "center_sample_50hz", "timestamp_seconds", "y_true", "fine_label",
                        "window_purity_3s"]].merge(
        raw[["subject_id", "center_sample_50hz", "y_true", "y_pred"] + [f"prob_{n}" for n in names]],
        on=["subject_id", "center_sample_50hz"], how="outer", suffixes=("", "_mstcn"), indicator=True,
        validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        raise AssertionError(f"Child {plan['child']}: MS-TCN++ grid differs from the Experiment-61 grid")
    if not (merged["y_true"] == merged["y_true_mstcn"]).all():
        raise AssertionError(f"Child {plan['child']}: truth differs from Experiment 61")
    merged = merged.drop(columns=["_merge", "y_true_mstcn"]).sort_values("center_sample_50hz")
    merged.to_csv(pred_path, index=False)
    E30.write_json(child_dir / "child_summary.json", {
        "status": "PASS", "completed_utc": utc_now(), "child": plan["child"], "selection_key": plan["key"],
        "locked_epoch": selection["locked_epoch"], "development_children": len(plan["development"]),
        "final_checkpoint_sha256": checkpoint_hash, "test_opened_after_checkpoint": True,
        "test_timestamps": len(merged), "inference_seconds": inference_seconds,
        "elapsed_seconds": perf_counter() - started, **stats})
    (child_dir / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
    del model, optimiser, test_blocks
    gc.collect()
    torch.cuda.empty_cache()
    return merged


def aggregate(config: dict[str, Any], out: Path) -> None:
    files = sorted(p for p in out.glob("children/child_*/predictions_held_out_child.csv")
                   if (p.parent / "_COMPLETE").exists())
    if not files:
        print("No completed children yet")
        return
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    names = list(config["model"]["class_names"])
    rows = []
    for subject, g in pred.groupby("subject_id"):
        t, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        f1 = []
        for k in np.unique(t):
            tp = np.sum((t == k) & (p == k)); fp = np.sum((t != k) & (p == k)); fn = np.sum((t == k) & (p != k))
            f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        row = {"subject_id": subject, "timestamps": len(g), "macro_f1": float(np.mean(f1))}
        for k, name in enumerate(names):
            row[f"abs_err_min_{name}"] = abs(int(np.sum(p == k)) - int(np.sum(t == k))) * 0.5 / 60
        row["macro_mae_min"] = float(np.mean([row[f"abs_err_min_{n}"] for n in names]))
        rows.append(row)
    pm = pd.DataFrame(rows)
    pred.to_csv(out / "harnet5_mstcnpp_loso_oof_predictions.csv", index=False)
    pm.to_csv(out / "participant_metrics_quick.csv", index=False)
    summary = {"children_complete": int(pm.subject_id.nunique()), "timestamps": int(len(pred)),
               "participant_macro_f1_mean": float(pm.macro_f1.mean()), "macro_mae_min_mean": float(pm.macro_mae_min.mean()),
               **{f"mae_min_{n}": float(pm[f"abs_err_min_{n}"].mean()) for n in names},
               "note": "Quick summary only; full analysis in scripts/64_compare_four_class_loso.py."}
    E30.write_json(out / "aggregate_summary.json", summary)
    print(json.dumps(summary, indent=1))


def preflight(config: dict[str, Any], children: list[str]) -> list[dict[str, Any]]:
    root = PROJECT / str(config["data"]["harnet5_loso_root"])
    plans = [plan_for(config, c) for c in children]
    problems = []
    for key in sorted({p["key"] for p in plans}):
        d = root / "selection" / key / "features"
        if not d.is_dir() or not any(d.glob("*.npz")):
            problems.append(f"missing selection features {d}")
    for c in children:
        d = root / "children" / f"child_{c}"
        if not (d / "_COMPLETE").exists() or not any((d / "features_final").glob("*.npz")):
            problems.append(f"Experiment-61 child {c} incomplete or without features_final")
    if problems:
        raise FileNotFoundError("\n".join(problems[:20]))
    model = new_model(config)
    print(json.dumps({"status": "PASS", "children": len(children), "selection_runs": len({p['key'] for p in plans}),
                      "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                      "example_plan": {k: (len(v) if isinstance(v, list) else v) for k, v in plans[0].items()}},
                     indent=1))
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--children", type=str, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    E30.CLASS_NAMES = tuple(config["model"]["class_names"])  # infer_blocks emits one probability per class
    out = PROJECT / str(config["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    children = sorted(outer_folds(config), key=int)
    if args.children:
        children = [c.strip() for c in args.children.split(",") if c.strip()]
    if args.aggregate_only:
        aggregate(config, out)
        return
    plans = preflight(config, children)
    if args.preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    shutil.copy2(args.config, out / "config_snapshot.yaml")
    workers = int(config["compute"]["feature_loading_workers"])
    runtime = E30.configure_runtime(int(config["training"]["seed"]), workers)
    E30.write_json(out / "environment.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
                                              "python": sys.version, **runtime})
    data = Loader(config)
    for plan in plans:
        if (out / "children" / f"child_{plan['child']}" / "_COMPLETE").exists():
            print(json.dumps({"child": plan["child"], "status": "already complete"}), flush=True)
            continue
        t0 = perf_counter()
        selection = selection_stage(config, plan, out, data, workers)
        refit_and_test(config, plan, selection, out, data, workers)
        print(json.dumps({"child": plan["child"], "status": "complete", "locked_epoch": selection["locked_epoch"],
                          "minutes": round((perf_counter() - t0) / 60, 1)}), flush=True)
    aggregate(config, out)


if __name__ == "__main__":
    main()
