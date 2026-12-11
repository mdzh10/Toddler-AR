"""Matched random-initialization control for Experiment 61; retain every final model.

Uses Experiment 61's selection, refit, datasets and inference functions directly.
Only model initialization changes. Feature-cache writes are disabled (I/O only).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "68_harnet5_scratch_four_class_loso"
BASELINE = ROOT / "61_harnet5_four_class_loso"
CONFIG = ROOT / "configs/68_harnet5_scratch_four_class_loso.yaml"

import h5py
import numpy as np
import pandas as pd
import torch
import yaml


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_script("exp68_original61", "61_harnet5_four_class_loso.py")
original_model = base.new_model
original_optimiser = base.make_optimiser
original_dataset = base.window_dataset
original_load = base.load_converted


def new_model(config):
    root, checkpoint = base.resolve_upstream(config)
    return base.build_harnet(arm="scratch", upstream_root=root, checkpoint=checkpoint,
        expected_checkpoint_sha256=config["upstream"]["checkpoint_sha256"],
        context_seconds=int(config["data"]["context_seconds"]),
        num_classes=int(config["model"]["classes"]),
        adaptive_temporal_pool=bool(config["model"]["adaptive_temporal_pool"]))


def make_optimiser(model, config):
    t = config["training"]
    groups = base.optimizer_parameter_groups(model, "scratch", float(t["encoder_learning_rate"]),
                                             float(t["classifier_learning_rate"]))
    optimiser = torch.optim.AdamW([{"params": g["params"], "lr": g["lr"]} for g in groups],
                                  weight_decay=float(t["weight_decay"]))
    return optimiser, [float(g["lr"]) for g in groups]


def restore_checkpoint(path, model, optimiser, scheduler, scaler):
    # Saved RNG states must remain on CPU; the original resume function maps them to CUDA.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimiser.load_state_dict(checkpoint["optimiser_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    scaler.load_state_dict(checkpoint["scaler_state"])
    stopping = base.EarlyStoppingState(**checkpoint["early_stopping"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    return int(checkpoint["epoch"]) + 1, stopping


base.new_model = new_model
base.make_optimiser = make_optimiser
base.transfer.restore_checkpoint = restore_checkpoint
# The inherited loops pass the full-finetune arm to freeze handling. Both scratch
# and pretrained_finetune train all parameters; neither freezes BatchNorm or weights.


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def verify_sources():
    for path, expected in base.read_json(OUT / "source_manifest.json").items():
        assert base.sha256_file(ROOT / path) == expected, f"Source changed: {path}"


def preflight(config):
    reference = yaml.safe_load((BASELINE / "config_snapshot.yaml").read_text())
    for section in ("data", "training", "selection", "compute", "evaluation", "upstream"):
        assert config[section] == reference[section], f"Unmatched {section}"
    assert config["model"] == reference["model"] | {"arms": ["scratch"]}
    assert config["cache"] == reference["cache"] | {
        "save_selection_features": False, "save_final_development_features": False}
    previous = base.read_json(BASELINE / "analysis/independent_validation.json")
    assert previous["status"] == "PASS"
    prediction = BASELINE / "harnet5_loso_oof_predictions.csv"
    assert base.sha256_file(prediction) == previous["prediction_sha256"]
    for child, checksum in previous["checkpoint_sha256"].items():
        assert base.sha256_file(BASELINE / "children" / f"child_{child}" / "HARNet5_final.pt") == checksum
    children = sorted(base.outer_assignment(config), key=int)
    assert len(children) == 48 and set(base.load_blocks(config)) == set(children)
    with h5py.File(ROOT / config["data"]["timeline_h5"], "r") as h5:
        assert set(h5["W1"]) == set(children)
    records = []
    seeds = sorted({int(config["training"]["seed"]) + k * 1000 for k in range(5)} |
                   {int(config["training"]["seed"]) + int(c) + 7 for c in children})
    for seed in seeds:
        base.set_seed(seed)
        scratch, sm = new_model(config)
        base.set_seed(seed)
        pretrained, pm = original_model(config)
        assert sm["pretrained_feature_tensors_loaded"] == 0
        assert pm["pretrained_feature_tensors_loaded"] == 131
        assert sm["total_parameters"] == pm["total_parameters"] == 4492612
        assert sm["trainable_parameters"] == pm["trainable_parameters"] == 4492612
        assert {k: v.shape for k, v in scratch.state_dict().items()} == {
            k: v.shape for k, v in pretrained.state_dict().items()}
        sh, ph = state_hash(scratch.classifier.state_dict()), state_hash(pretrained.classifier.state_dict())
        assert sh == ph, "Classifier initialization must be identical at matched seeds"
        se, pe = state_hash(scratch.feature_extractor.state_dict()), state_hash(pretrained.feature_extractor.state_dict())
        assert se != pe
        a, _ = make_optimiser(scratch, config)
        baseline_opt, _ = original_optimiser(pretrained, config)
        assert [g["lr"] for g in a.param_groups] == [g["lr"] for g in baseline_opt.param_groups]
        assert [sum(p.numel() for p in g["params"]) for g in a.param_groups] == [
            sum(p.numel() for p in g["params"]) for g in baseline_opt.param_groups]
        records.append({"seed": seed, "classifier_sha256_both_arms": sh,
                        "scratch_encoder_sha256": se, "pretrained_encoder_sha256": pe})
        del scratch, pretrained, a, baseline_opt
    result = {"status": "PASS", "children": 48, "selection_runs": 5,
              "same_model_trainable_parameters": 4492612, "pretrained_tensors_loaded_by_scratch": 0,
              "paired_initializations": records, "baseline_predictions_sha256": previous["prediction_sha256"],
              "baseline_checkpoints_sha256": previous["checkpoint_sha256"],
              "matched_sections": ["data", "training", "selection", "compute", "evaluation", "upstream"],
              "only_learning_change": "encoder initialization; each arm selects its own epochs and LR trajectory",
              "io_change": "feature caches disabled; all selection and final weights retained"}
    base.write_json(OUT / "preflight.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in (
        "paired_initializations", "baseline_checkpoints_sha256")}), flush=True)


def guarded_stage(config, plan, stage):
    """Check participant sets and dataset counts against 61 before any optimization."""
    if stage == "selection":
        ref = base.read_json(BASELINE / "selection" / plan["key"] / "selection_summary.json")
        expected_subjects = set(plan["inner_train"] + plan["inner_validation"])
    else:
        ref = base.read_json(BASELINE / "children" / f"child_{plan['child']}" / "refit_summary.json")
        expected_subjects = set(plan["development"])
    def load_checked(cfg, subjects):
        assert set(subjects) == expected_subjects and plan["child"] not in subjects
        return original_load(cfg, subjects)
    def dataset_checked(cfg, timelines, training_windows):
        ds = original_dataset(cfg, timelines, training_windows)
        expected = set(plan["inner_train"] if training_windows else plan["inner_validation"]) if stage == "selection" else set(plan["development"])
        assert set(timelines) == expected
        assert len(ds) == ref["training_windows" if training_windows else "validation_windows"]
        if training_windows:
            counts, weights = base.balanced_class_weights(np.asarray(ds.targets), 4,
                float(cfg["training"]["class_weight_minimum"]), float(cfg["training"]["class_weight_maximum"]))
            assert counts.tolist() == ref["training_window_class_counts"]
            assert np.array_equal(weights, np.asarray(ref["class_weights"], dtype=weights.dtype))
        return ds
    base.load_converted, base.window_dataset = load_checked, dataset_checked


def test_saved(config, plan, final_path, directory):
    stored = torch.load(final_path, map_location="cpu", weights_only=False)
    assert stored["training_stage"] == "loso_full_development_refit"
    assert stored["held_out_child"] == plan["child"]
    assert stored["development_subjects"] == plan["development"]
    model, meta = new_model(config)
    assert meta["pretrained_feature_tensors_loaded"] == 0
    model.load_state_dict(stored["model_state"], strict=True)
    model.cuda().eval()
    pred = base.write_features(config, model, [plan["child"]], None, predictions=True)
    ref = pd.read_csv(BASELINE / "children" / f"child_{plan['child']}" / "predictions_held_out_child.csv")
    columns = ["subject_id", "block_id", "center_sample_50hz", "timestamp_seconds", "y_true", "fine_label", "window_purity_3s"]
    pd.testing.assert_frame_equal(pred[columns].astype({"subject_id": str}).reset_index(drop=True),
        ref[columns].astype({"subject_id": str}).reset_index(drop=True), check_dtype=False)
    pred.to_csv(directory / "predictions_held_out_child.csv", index=False)
    del model, stored
    gc.collect()
    torch.cuda.empty_cache()
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    config = yaml.safe_load(CONFIG.read_text())
    assert (ROOT / config["output_directory"]).resolve() == OUT
    if (OUT / "source_manifest.json").exists():
        verify_sources()
    else:
        paths = ["scripts/68_harnet5_scratch_four_class_loso.py", "scripts/68b_validate_harnet5_scratch_loso.py",
                 "scripts/69_compare_harnet5_pretraining_loso.py", "scripts/run_68_harnet5_pretraining_ablation.py",
                 "scripts/61_harnet5_four_class_loso.py", "scripts/09_train_harnet10_behavior_transfer.py",
                 "src/toddler_ar/harnet.py", "src/toddler_ar/deep_data.py", "src/toddler_ar/deep_training.py",
                 "configs/68_harnet5_scratch_four_class_loso.yaml", "third_party/ssl-wearables/sslearning/models/accNet.py"]
        base.write_json(OUT / "source_manifest.json", {p: base.sha256_file(ROOT / p) for p in paths})
    shutil.copy2(CONFIG, OUT / "config_snapshot.yaml")
    assert torch.cuda.is_available(), "CUDA required"
    runtime = base.transfer.configure_runtime(int(config["training"]["seed"]), int(config["compute"]["dataloader_workers"]))
    preflight(config)
    base.write_json(OUT / "environment.json", {"python": sys.version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), **runtime})
    if args.preflight_only:
        return
    children = sorted(base.outer_assignment(config), key=int)
    for child in children:
        directory = OUT / "children" / f"child_{child}"
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "_COMPLETE").exists():
            refit = base.read_json(directory / "refit_summary.json")
            assert base.sha256_file(directory / "HARNet5_final.pt") == refit["final_checkpoint_sha256"]
            continue
        plan = base.selection_plan(config, child)
        base.write_json(OUT / "training_status.json", {"stage": "selection", "child": child,
            "selection_key": plan["key"], "completed_children": len(list(OUT.glob("children/child_*/_COMPLETE"))), "updated_utc": base.utc_now()})
        guarded_stage(config, plan, "selection")
        selection = base.run_selection(config, plan, OUT, runtime)
        assert selection["model"]["arm"] == "scratch" and selection["model"]["pretrained_feature_tensors_loaded"] == 0
        base.write_json(OUT / "training_status.json", {"stage": "refit", "child": child,
            "selection_key": plan["key"], "locked_epoch": selection["locked_epoch"], "updated_utc": base.utc_now()})
        guarded_stage(config, plan, "refit")
        final = base.run_refit(config, plan, selection, directory, runtime)
        pred = test_saved(config, plan, final, directory)
        base.write_json(directory / "child_summary.json", {"child": child, "selection_key": plan["key"],
            "locked_epoch": selection["locked_epoch"], "test_timestamps": len(pred),
            "final_checkpoint_sha256": base.sha256_file(final), "arm": "scratch", "completed_utc": base.utc_now()})
        (directory / "_COMPLETE").write_text(base.utc_now())
        print(json.dumps({"child": child, "status": "complete", "test_timestamps": len(pred)}), flush=True)
    base.aggregate(config, OUT)
    shutil.copy2(OUT / "harnet5_loso_oof_predictions.csv", OUT / "harnet5_scratch_loso_oof_predictions.csv")
    base.write_json(OUT / "training_status.json", {"stage": "all", "status": "complete", "completed_children": 48,
                                                   "updated_utc": base.utc_now()})


if __name__ == "__main__":
    main()
