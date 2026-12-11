"""Validate LOSO feature inputs or completed Experiment-62/63 outputs independently.

Usage: --inputs-only, --experiment 62, or --experiment 63.
Validation does not import the training implementations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "61_harnet5_four_class_loso"
KEYS = ["subject_id", "center_sample_50hz"]
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def inputs():
    assert read(SOURCE / "analysis/independent_validation.json")["status"] == "PASS"
    config = yaml.safe_load((ROOT / "configs/62_harnet5_mstcnpp_four_class_loso.yaml").read_text())
    prior = yaml.safe_load((ROOT / "configs/harnet5_mstcnpp_corrected_selection.yaml").read_text())
    for key, value in prior["model"].items():
        if key != "classes":
            assert config["model"][key] == value, (key, value)
    assert config["model"]["classes"] == 4 and config["model"]["class_names"] == NAMES
    for key, value in prior["training"].items():
        if key not in ("outer_folds", "refit_policy"):
            assert config["training"][key] == value, (key, value)
    reference = pd.read_csv(SOURCE / "harnet5_loso_oof_predictions.csv")
    expected = {str(s): g.center_sample_50hz.to_numpy() for s, g in reference.groupby("subject_id")}
    folds = pd.read_csv(ROOT / "03_subject_splits/outer_folds.csv").set_index("subject_id").outer_fold.to_dict()
    directories = []
    for group in range(5):
        split = read(SOURCE / "selection" / f"group_{group}" / "subject_split.json")
        assert set(map(int, split["inner_train"])) == {s for s, f in folds.items() if f not in (group, (group + 1) % 5)}
        assert set(map(int, split["inner_validation"])) == {s for s, f in folds.items() if f == (group + 1) % 5}
        directories.append((SOURCE / "selection" / f"group_{group}" / "features",
                            set(split["inner_train"]) | set(split["inner_validation"])))
    for child in expected:
        assert (SOURCE / "children" / f"child_{child}" / "_COMPLETE").exists()
        directories.append((SOURCE / "children" / f"child_{child}" / "features_final", set(expected)))
    count = 0
    for directory, subjects in directories:
        seen = {}
        for path in sorted(directory.glob("subject_*.npz")):
            subject = path.name.split("_")[1]
            assert subject in subjects
            with np.load(path) as z:
                features, centers = z["features"], z["center_sample_50hz"]
                assert features.dtype == np.float16 and features.shape == (len(centers), 512)
                assert np.isfinite(features).all(), str(path)
                assert len(centers) and (centers % 25 == 0).all()
                assert (np.diff(centers) == 25).all()
                seen.setdefault(subject, []).append(centers)
            count += 1
        assert set(seen) == subjects, str(directory)
        for subject in subjects:
            centers = np.concatenate(seen[subject])
            assert len(np.unique(centers)) == len(centers)
            assert np.array_equal(np.sort(centers), expected[subject]), (str(directory), subject)
    result = {"status": "PASS", "feature_directories": len(directories), "feature_files": count,
              "all_cache_shapes_finiteness_subjects_and_grids": "PASS", "recipe_matches_experiment_56": "PASS",
              "shared_selection_splits": "PASS", "four_class_smoothing_denominator": "class count (fixed from 5)"}
    (ROOT / "62_harnet5_mstcnpp_four_class_loso/input_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def completed(experiment):
    tag, filename, checkpoint = (("harnet5_mstcnpp", "harnet5_mstcnpp_loso_oof_predictions.csv", "mstcnpp_final.pt")
                                if experiment == 62 else
                                ("monoselfpab", "monoselfpab_loso_oof_predictions.csv", None))
    directory = ROOT / f"{experiment}_{tag}_four_class_loso"
    reference = pd.read_csv(SOURCE / "harnet5_loso_oof_predictions.csv").sort_values(KEYS).reset_index(drop=True)
    pred = pd.read_csv(directory / filename).sort_values(KEYS).reset_index(drop=True)
    assert len(pred) == len(reference) == 112583 and pred.subject_id.nunique() == 48
    assert not pred.duplicated(KEYS).any()
    pd.testing.assert_frame_equal(pred[KEYS + ["block_id", "y_true", "fine_label"]],
                                  reference[KEYS + ["block_id", "y_true", "fine_label"]], check_dtype=False)
    probabilities = pred[[f"prob_{n}" for n in NAMES]].to_numpy()
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
    assert np.allclose(probabilities.sum(1), 1, atol=2e-4)
    assert np.array_equal(probabilities.argmax(1), pred.y_pred)
    rows = []
    for subject, g in pred.groupby("subject_id"):
        child_dir = directory / "children" / f"child_{subject}"
        assert (child_dir / "_COMPLETE").exists()
        child = pd.read_csv(child_dir / "predictions_held_out_child.csv").sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(g.reset_index(drop=True), child, check_dtype=False)
        summary = read(child_dir / "child_summary.json")
        assert summary["status"] == "PASS" and summary["development_children"] == 47
        assert summary["test_opened_after_checkpoint"] and summary["test_timestamps"] == len(g)
        key = summary["selection_key"]
        if checkpoint:
            assert checksum(child_dir / checkpoint) == summary["final_checkpoint_sha256"]
            selection = read(directory / "selection" / key / "selection_summary.json")
            history = pd.read_csv(child_dir / "refit_history.csv")
            assert np.allclose(history.learning_rate_used, selection["learning_rate_trajectory"], rtol=0, atol=1e-14)
        else:
            selection_dir = directory / "selection" / key / "pretrained"
            selection = read(selection_dir / "training_summary.json")
            assert summary["locked_epoch"] == selection["best_epoch"]
            history = pd.read_csv(child_dir / "mono_refit/refit_history.csv")
            source_history = pd.read_csv(selection_dir / "training_history.csv").iloc[:len(history)]
            assert np.allclose(history.encoder_lr, source_history.encoder_lr_before, rtol=0, atol=1e-14)
            assert np.allclose(history.head_lr, source_history.head_lr_before, rtol=0, atol=1e-14)
            manifest = pd.read_csv(child_dir / "development_tokens/development_block_manifest.csv")
            assert set(manifest.subject_id) == set(reference.subject_id) - {subject}
            test_manifest = pd.read_csv(child_dir / "test_tokens/development_block_manifest.csv")
            assert set(test_manifest.subject_id) == {subject}
            assert summary["checkpoint_completed_utc"] <= summary["test_opened_utc"]
            assert read(child_dir / "test_cache_summary.json")["outer_test_sensor_arrays_opened"]
            # The refit summary records hashes even though generated per-child models are removed.
            assert read(child_dir / "mono_refit/refit_summary.json")["checkpoint_sha256"] == summary["final_checkpoint_sha256"]
        assert len(history) == int(summary["locked_epoch"])
        assert np.isfinite(history.train_loss).all()
        t, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        errors = np.abs(np.bincount(t, minlength=4) - np.bincount(p, minlength=4)) / 120.0
        rows.append({"subject_id": subject, "macro_f1": f1_score(t, p, labels=np.unique(t), average="macro", zero_division=0),
                     "macro_mae_min": errors.mean(), **{f"abs_err_min_{n}": errors[i] for i, n in enumerate(NAMES)}})
    computed = pd.DataFrame(rows).set_index("subject_id").sort_index()
    quick = pd.read_csv(directory / "participant_metrics_quick.csv").set_index("subject_id").sort_index()
    assert np.allclose(computed, quick[computed.columns], rtol=0, atol=1e-12)
    result = {"status": "PASS", "experiment": experiment, "children": 48, "timestamps": len(pred),
              "identical_reference_grid_truth_and_fine_labels": "PASS", "probabilities": "PASS",
              "locked_epoch_and_learning_rate_replay": "PASS", "independent_metrics": "PASS",
              "prediction_sha256": checksum(directory / filename),
              "macro_f1": computed.macro_f1.mean(), "macro_mae_min": computed.macro_mae_min.mean()}
    (directory / "independent_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs-only", action="store_true")
    group.add_argument("--experiment", type=int, choices=[62, 63])
    args = parser.parse_args()
    inputs() if args.inputs_only else completed(args.experiment)
