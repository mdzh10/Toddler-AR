"""Independently validate splits, checkpoints, labels and saved-model replay for 68."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp68_validation_driver", ROOT / "scripts/68_harnet5_scratch_four_class_loso.py")
driver = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = driver
spec.loader.exec_module(driver)
base, OUT, BASELINE = driver.base, driver.OUT, driver.BASELINE
KEYS = ["subject_id", "center_sample_50hz"]


def participant_metrics(frame):
    rows = []
    for child, g in frame.groupby("subject_id"):
        truth, pred = g.y_true.to_numpy(), g.y_pred.to_numpy()
        errors = np.abs(np.bincount(truth, minlength=4) - np.bincount(pred, minlength=4)) / 120.0
        rows.append({"subject_id": child,
            "macro_f1": f1_score(truth, pred, labels=np.unique(truth), average="macro", zero_division=0),
            "macro_mae_min": errors.mean(),
            **{f"abs_err_min_{name}": errors[k] for k, name in enumerate(["CARRIED", "SED", "LPA", "MVPA"])}})
    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=str)
    args = parser.parse_args()
    driver.verify_sources()
    config = yaml.safe_load((OUT / "config_snapshot.yaml").read_text())
    base.transfer.configure_runtime(config["training"]["seed"], config["compute"]["dataloader_workers"])
    audit = base.read_json(OUT / "preflight.json")
    assert audit["status"] == "PASS" and audit["pretrained_tensors_loaded_by_scratch"] == 0
    assert base.sha256_file(BASELINE / "harnet5_loso_oof_predictions.csv") == audit["baseline_predictions_sha256"]
    children = [args.child] if args.child else sorted(base.outer_assignment(config), key=int)
    frames, weights_index = [], []
    with h5py.File(ROOT / config["data"]["timeline_h5"], "r") as handle:
        for child in children:
            directory = OUT / "children" / f"child_{child}"
            assert (directory / "_COMPLETE").exists()
            plan = base.selection_plan(config, child)
            stored = torch.load(directory / "HARNet5_final.pt", map_location="cpu", weights_only=False)
            refit = base.read_json(directory / "refit_summary.json")
            selection = base.read_json(OUT / "selection" / plan["key"] / "selection_summary.json")
            original = base.read_json(BASELINE / "children" / f"child_{child}" / "refit_summary.json")
            assert stored["held_out_child"] == child and stored["development_subjects"] == plan["development"]
            assert len(stored["development_subjects"]) == 47 and child not in stored["development_subjects"]
            assert stored["training_stage"] == "loso_full_development_refit"
            for key in ("training_windows", "training_window_class_counts", "class_weights", "development_children", "selection_key"):
                assert refit[key] == original[key], (child, key)
            for summary in (refit, selection):
                assert summary["status"] == "PASS" and summary["model"]["arm"] == "scratch"
                assert summary["model"]["pretrained_feature_tensors_loaded"] == 0
                assert summary["model"]["trainable_parameters"] == 4492612
            split = base.read_json(OUT / "selection" / plan["key"] / "subject_split.json")
            assert split == base.read_json(BASELINE / "selection" / plan["key"] / "subject_split.json")
            assert set(split["inner_train"]) == set(plan["inner_train"])
            assert set(split["inner_validation"]) == set(plan["inner_validation"])
            assert child not in split["inner_train"] + split["inner_validation"]
            original_selection = base.read_json(BASELINE / "selection" / plan["key"] / "selection_summary.json")
            for key in ("inner_train_children", "inner_validation_children", "training_windows", "validation_windows", "training_window_class_counts", "class_weights"):
                assert selection[key] == original_selection[key]
            assert base.sha256_file(OUT / "selection" / plan["key"] / "best_checkpoint.pt") == selection["best_checkpoint_sha256"]
            history = pd.read_csv(directory / "refit_history.csv")
            assert history.epoch.tolist() == list(range(1, selection["locked_epoch"] + 1))
            assert history.learning_rates.map(json.loads).tolist() == selection["learning_rate_trajectory"]
            assert stored["epoch"] == refit["locked_epoch"] == selection["locked_epoch"]
            checksum = base.sha256_file(directory / "HARNet5_final.pt")
            assert checksum == refit["final_checkpoint_sha256"]
            assert base.sha256_file(BASELINE / "children" / f"child_{child}" / "HARNet5_final.pt") == audit["baseline_checkpoints_sha256"][child]
            pred = pd.read_csv(directory / "predictions_held_out_child.csv").sort_values(KEYS).reset_index(drop=True)
            reference = pd.read_csv(BASELINE / "children" / f"child_{child}" / "predictions_held_out_child.csv").sort_values(KEYS).reset_index(drop=True)
            columns = KEYS + ["block_id", "y_true", "fine_label", "timestamp_seconds", "window_purity_3s"]
            pd.testing.assert_frame_equal(pred[columns], reference[columns], check_dtype=False)
            assert not pred.duplicated(KEYS).any() and pred.subject_id.eq(int(child)).all()
            probcols = [f"prob_{n}" for n in base.class_names(config)]
            p = pred[probcols].to_numpy()
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            assert np.allclose(p.sum(1), 1, atol=2e-6) and np.array_equal(p.argmax(1), pred.y_pred)
            centers = pred.center_sample_50hz.to_numpy()
            source = handle["W1"][child]
            assert source["valid_mask"][centers].all()
            assert np.array_equal(source["y_behavior"][centers], pred.y_true)
            assert np.array_equal(source["y_orig"][centers], pred.fine_label)
            model, _ = driver.new_model(config)
            model.load_state_dict(stored["model_state"], strict=True)
            model.cuda().eval()
            replay = base.write_features(config, model, [child], None, predictions=True).sort_values(KEYS).reset_index(drop=True)
            delta = np.max(np.abs(replay[probcols].to_numpy() - p))
            assert delta < 2e-6, (child, delta)
            assert np.array_equal(replay.y_pred, pred.y_pred)
            frames.append(pred)
            weights_index.append({"subject_id": child, "checkpoint": str(directory / "HARNet5_final.pt"),
                "checkpoint_sha256": checksum, "selection_key": plan["key"], "locked_epoch": selection["locked_epoch"],
                "maximum_probability_replay_difference": float(delta)})
            print(json.dumps({"child": child, "status": "PASS", "saved_model_replay_max_difference": float(delta)}), flush=True)
            del model, stored
            torch.cuda.empty_cache()
    pred = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    pm = participant_metrics(pred)
    if not args.child:
        assert len(children) == 48 and len(pred) == 112583
        aggregate = pd.read_csv(OUT / "harnet5_scratch_loso_oof_predictions.csv").sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(pred, aggregate)
        quick = pd.read_csv(OUT / "participant_metrics_quick.csv").sort_values("subject_id").reset_index(drop=True)
        assert np.allclose(pm, quick[pm.columns], atol=1e-12, rtol=0)
        pd.DataFrame(weights_index).to_csv(OUT / "saved_weights_index.csv", index=False)
        pm.to_csv(OUT / "participant_metrics_independent.csv", index=False)
    result = {"status": "PASS", "children": len(children), "timestamps": len(pred),
        "all_saved_weights_replayed": True, "macro_f1": float(pm.macro_f1.mean()),
        "macro_mae_min": float(pm.macro_mae_min.mean()), "checkpoints": weights_index,
        "updated_utc": base.utc_now()}
    base.write_json(OUT / (f"validation_child_{args.child}.json" if args.child else "independent_validation.json"), result)


if __name__ == "__main__":
    main()
