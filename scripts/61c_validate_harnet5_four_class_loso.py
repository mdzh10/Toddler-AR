"""Independent checks of Experiment 61 predictions, split metadata, and 61b results.

Recomputes classification and duration metrics directly, without importing 60b/61b.
Run after 61b, before training further models. The child is the statistical unit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "61_harnet5_four_class_loso"
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
KEYS = ["subject_id", "center_sample_50hz"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(frame):
    rows = []
    for subject, g in frame.groupby("subject_id"):
        truth, pred = g.y_true.to_numpy(), g.y_pred.to_numpy()
        errors = np.abs(np.bincount(pred, minlength=4) - np.bincount(truth, minlength=4)) / 120.0
        rows.append({"subject_id": subject,
                     "macro_f1": f1_score(truth, pred, labels=np.unique(truth), average="macro", zero_division=0),
                     "macro_mae_min": errors.mean(),
                     **{f"abs_err_min_{name}": errors[i] for i, name in enumerate(NAMES)}})
    return pd.DataFrame(rows).set_index("subject_id").sort_index()


def main():
    pred_path = EXP / "harnet5_loso_oof_predictions.csv"
    pred = pd.read_csv(pred_path).sort_values(KEYS).reset_index(drop=True)
    folds = pd.read_csv(ROOT / "03_subject_splits/outer_folds.csv").set_index("subject_id").outer_fold.to_dict()
    assert set(pred.subject_id) == set(folds) and len(pred) == 112583
    assert not pred.duplicated(KEYS).any()
    p = pred[[f"prob_{name}" for name in NAMES]].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1, atol=2e-4)
    assert np.array_equal(p.argmax(1), pred.y_pred)
    assert pred.y_true.between(0, 3).all() and pred.y_pred.between(0, 3).all()
    assert np.array_equal(pred.center_sample_50hz / 50, pred.timestamp_seconds)
    # Independent fine-code mapping: 0 CARRIED, 1 SED, 2 LPA, 3 MVPA.
    mapping = {**dict.fromkeys([0, 9, 14], 0), **dict.fromkeys([5, 8, 10, 16], 1),
               **dict.fromkeys([7, 15, 19, 20, 21], 2),
               **dict.fromkeys([1, 2, 3, 6, 11, 12, 13, 17, 18, 22, 23], 3)}
    assert np.array_equal(pred.fine_label.map(mapping), pred.y_true)
    checkpoints = {}
    with h5py.File(ROOT / "57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5", "r") as h5:
        for subject, g in pred.groupby("subject_id"):
            centers = g.center_sample_50hz.to_numpy()
            source = h5["W1"][str(subject)]
            assert np.array_equal(source["y_behavior"][centers], g.y_true)
            assert np.array_equal(source["y_orig"][centers], g.fine_label)
            assert source["valid_mask"][centers].all()
            directory = EXP / "children" / f"child_{subject}"
            assert (directory / "_COMPLETE").exists()
            child = pd.read_csv(directory / "predictions_held_out_child.csv").sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(g.reset_index(drop=True), child, check_dtype=False)
            summary = json.loads((directory / "refit_summary.json").read_text())
            assert summary["status"] == "PASS" and summary["development_children"] == 47
            key = f"group_{folds[subject]}"
            assert summary["selection_key"] == key
            split = json.loads((EXP / "selection" / key / "subject_split.json").read_text())
            train, val = set(map(int, split["inner_train"])), set(map(int, split["inner_validation"]))
            assert train == {s for s, f in folds.items() if f not in (folds[subject], (folds[subject] + 1) % 5)}
            assert val == {s for s, f in folds.items() if f == (folds[subject] + 1) % 5}
            assert subject not in train | val and not train & val
            checksum = sha256(directory / "HARNet5_final.pt")
            assert checksum == summary["final_checkpoint_sha256"]
            checkpoints[str(subject)] = checksum
    native = metrics(pred)
    quick = pd.read_csv(EXP / "participant_metrics_quick.csv").set_index("subject_id").sort_index()
    assert np.allclose(native, quick[native.columns], atol=1e-12, rtol=0)
    reported = pd.read_csv(EXP / "analysis/participant_metrics.csv")
    actual = reported.query("model == 'HARNet5' and evaluation == 'native'").set_index("subject_id").sort_index()
    assert np.allclose(native, actual[native.columns], atol=1e-12, rtol=0)
    classical = []
    common_keys = None
    for path in sorted((ROOT / "60_classical_four_class_loso/out").glob("predictions_*.parquet")):
        data = pd.read_parquet(path)
        data = data[data.context_s == data.selected_context_s].copy()
        data = data.rename(columns={"center_sample": "center_sample_50hz"})
        keys = set(map(tuple, data[KEYS].to_numpy()))
        assert len(keys) == len(data) == 110582 and data.subject_id.nunique() == 48
        if common_keys is None:
            common_keys = keys
        assert keys == common_keys
        aligned = data.merge(pred[KEYS + ["y_true", "fine_label"]], on=KEYS, validate="one_to_one")
        assert len(aligned) == len(data)
        assert np.array_equal(aligned.y_true_x, aligned.y_true_y.map({0: 3, 1: 0, 2: 1, 3: 2}))
        assert np.array_equal(aligned.fine, aligned.fine_label)
        # Convert the classical coding into the HDF5 coding used by independent metrics().
        data.y_true = data.y_true.map({0: 1, 1: 2, 2: 3, 3: 0})
        data.y_pred = data.y_pred.map({0: 1, 1: 2, 2: 3, 3: 0})
        computed = metrics(data)
        model = data.model.iloc[0]
        saved = reported[(reported.model == model) & (reported.evaluation == "common")].set_index("subject_id").sort_index()
        assert np.allclose(computed, saved[computed.columns], atol=1e-12, rtol=0)
        classical.append((model, computed))
    common = pred[np.fromiter((tuple(v) in common_keys for v in pred[KEYS].to_numpy()), dtype=bool)]
    common_pm = metrics(common)
    common_reported = reported.query("model == 'HARNet5' and evaluation == 'common'").set_index("subject_id").sort_index()
    assert np.allclose(common_pm, common_reported[common_pm.columns], atol=1e-12, rtol=0)
    legacy = pd.read_csv(ROOT / "60_classical_four_class_loso/results/model_window_summary.csv")
    for model, pm in classical:
        original = legacy[(legacy.model == model) & (legacy.window == "selected")].iloc[0]
        assert np.allclose(pm.mean(), original[pm.columns].astype(float), atol=1e-12, rtol=0)
    summary = json.loads((EXP / "analysis/summary.json").read_text())
    for metric in ("macro_mae_min", "macro_f1"):
        raw_p = [wilcoxon(np.round((common_pm[metric] - pm[metric]).to_numpy(), 12),
                          zero_method="pratt").pvalue for _, pm in classical]
        order = np.argsort(raw_p)
        adjusted = np.empty(len(raw_p))
        adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(raw_p)[order] * np.arange(len(raw_p), 0, -1)))
        for (model, pm), p_holm in zip(classical, adjusted):
            contrast = next(c for c in summary["inference_common_grid"][metric]["contrasts"]
                            if c["contrast"] == f"HARNet5 - {model}")
            assert np.isclose(contrast["mean_diff"], (common_pm[metric] - pm[metric]).mean(), atol=1e-12)
            assert np.isclose(contrast["p_holm"], p_holm, atol=1e-12)
    result = {"status": "PASS", "children": 48, "native_timestamps": len(pred), "common_timestamps": len(common),
              "canonical_labels_fine_mapping_probabilities_and_child_files": "PASS",
              "all_48_checkpoint_hashes_and_selection_splits": "PASS",
              "independent_native_common_and_classical_metrics": "PASS", "holm_tests": "PASS",
              "prediction_sha256": sha256(pred_path), "checkpoint_sha256": checkpoints,
              "native_macro_f1": native.macro_f1.mean(), "native_macro_mae_min": native.macro_mae_min.mean(),
              "common_macro_f1": common_pm.macro_f1.mean(), "common_macro_mae_min": common_pm.macro_mae_min.mean()}
    (EXP / "analysis/independent_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "checkpoint_sha256"}, indent=2))


if __name__ == "__main__":
    main()
