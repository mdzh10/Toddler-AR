"""Validate standalone LOSO fits and compare them on the locked paper timeline.

Writes only under Experiment 149. Existing manuscript, tables and inference
families are unchanged. The six added paired tests form a separate exploratory
family (2 comparators x recognition, segmentation and duration endpoints).
"""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "149_raw_mstcnpp_four_class_loso"
OUT = RUN / "analysis"
RAW = "MS-TCN++ raw XYZ"
BASELINES = {
    "HARNet5 pretrained": ROOT / "61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv",
    "HARNet5+MS-TCN++": ROOT / "62_harnet5_mstcnpp_four_class_loso/harnet5_mstcnpp_loso_oof_predictions.csv",
}
METRICS = ["macro_f1", "accuracy", "segment_f1_10", "segment_f1_25", "segment_f1_50", "edit", "macro_mae_min"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def interval(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(20261027)
    means = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    low, high = np.quantile(means, [.025, .975])
    return float(values.mean()), float(low), float(high)


def holm(pvalues):
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    running = 0.
    for i, index in enumerate(order):
        running = max(running, (len(order)-i)*pvalues[index])
        adjusted[index] = min(1., running)
    return adjusted


def validate_weights(helper):
    import yaml
    children = sorted(helper.Store(yaml.safe_load((RUN / "config_snapshot.yaml").read_text())).folds, key=int)
    checks = []
    for child in children:
        directory = RUN / f"children/child_{child}"
        assert (directory / "_COMPLETE").exists()
        summary = json.loads((directory / "child_summary.json").read_text())
        split = json.loads((directory / "subject_split.json").read_text())
        final = directory / "raw_mstcnpp_final.pt"
        assert helper.sha(final) == summary["checkpoint_sha256"]
        payload = torch.load(final, map_location="cpu", weights_only=False)
        assert set(payload["development_children"]) == set(children)-{child}
        assert payload["config"]["model"]["input_channels"] == 3
        model = helper.model_for(payload["config"])
        model.load_state_dict(payload["model_state"], strict=True)
        selected = json.loads((RUN / f"selection/{payload['selection_key']}/selection_summary.json").read_text())
        assert payload["initial_state_sha256"] == selected["initial_state_sha256"]
        assert child not in split["train"]+split["validation"]
        assert child not in payload["training_statistics"]["children"]
        assert len(payload["training_statistics"]["children"]) == 47
        history = pd.read_csv(directory / "refit_history.csv")
        assert len(history) == payload["locked_epoch"] == selected["locked_epoch"]
        assert np.allclose(history.learning_rate_used, selected["learning_rate_trajectory"], rtol=1e-12, atol=1e-15)
        checks.append(dict(child=child, checkpoint_sha256=summary["checkpoint_sha256"], epochs=len(history)))
    return checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    helper = load_module("standalone_149_analysis_helper", ROOT / "scripts/149_raw_mstcnpp_four_class_loso.py")
    metrics = load_module("retained_140_metrics_for_151", ROOT / "scripts/140_retained_temporal_evaluation.py")
    checkpoints = validate_weights(helper)
    raw = pd.read_csv(RUN / "raw_mstcnpp_loso_oof_predictions.csv")
    assert len(raw) == 112583 and raw.subject_id.nunique() == 48
    assert not raw.duplicated(["subject_id", "center_sample_50hz"]).any()
    probability = raw[[f"prob_{n}" for n in helper.NAMES]].to_numpy()
    assert np.isfinite(probability).all() and (probability >= 0).all()
    assert np.allclose(probability.sum(1), 1, atol=2e-5)
    assert np.array_equal(probability.argmax(1), raw.y_pred)
    grid = pd.read_parquet(ROOT / "60_classical_four_class_loso/out/predictions_LightGBM.parquet")
    grid = grid.loc[grid.context_s == grid.selected_context_s, ["subject_id", "center_sample", "y_true", "fine"]]
    grid = grid.rename(columns={"center_sample": "center_sample_50hz", "y_true": "reference_classical", "fine": "reference_fine"})
    assert len(grid) == 110582 and not grid.duplicated(["subject_id", "center_sample_50hz"]).any()
    grid["reference_h5"] = grid.reference_classical.map({0: 1, 1: 2, 2: 3, 3: 0})
    frames = {RAW: raw, **{name: pd.read_csv(path) for name, path in BASELINES.items()}}
    native_reference = raw[["subject_id", "center_sample_50hz", "block_id", "y_true", "fine_label"]].sort_values(["subject_id", "center_sample_50hz"]).reset_index(drop=True)
    participant_rows, duration_rows, common_raw = [], [], None
    for name, frame in frames.items():
        keys = ["subject_id", "center_sample_50hz"]
        actual = frame[native_reference.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, native_reference, check_dtype=False)
        common = frame.merge(grid, on=keys, how="inner", validate="one_to_one")
        assert len(common) == 110582
        assert common.y_true.eq(common.reference_h5).all() and common.fine_label.eq(common.reference_fine).all()
        if name == RAW:
            common_raw = common
            common.to_csv(OUT / "common_predictions.csv", index=False)
        for support, evaluated in [("native", frame), ("common", common)]:
            for child, part in evaluated.groupby("subject_id"):
                part = part.sort_values("center_sample_50hz").reset_index(drop=True)
                row = metrics.metrics(part, part.y_pred.to_numpy(np.int64))
                row.update(model=name, evaluation=support, subject_id=int(child), timestamps=len(part))
                participant_rows.append(row)
                for k, group in enumerate(helper.NAMES):
                    truth = int(part.y_true.eq(k).sum())/120
                    predicted = int(part.y_pred.eq(k).sum())/120
                    fp = int((part.y_true.ne(k) & part.y_pred.eq(k)).sum())/120
                    fn = int((part.y_true.eq(k) & part.y_pred.ne(k)).sum())/120
                    duration_rows.append(dict(model=name, evaluation=support, subject_id=int(child), group=group,
                        reference_minutes=truth, predicted_minutes=predicted, signed_error_minutes=predicted-truth,
                        absolute_error_minutes=abs(predicted-truth), gross_mismatch_minutes=fp+fn))
        confusion = np.bincount(4*common.y_true.to_numpy(np.int64)+common.y_pred.to_numpy(np.int64), minlength=16).reshape(4,4)
        pd.DataFrame(confusion, index=helper.NAMES, columns=helper.NAMES).to_csv(OUT / (name.replace("+", "_").replace(" ", "_") + "_confusion_counts.csv"))
    participants = pd.DataFrame(participant_rows)
    participants.to_csv(OUT / "participant_metrics.csv", index=False)
    pd.DataFrame(duration_rows).to_csv(OUT / "class_duration_metrics.csv", index=False)
    summaries = []
    primary = pd.read_csv(ROOT.parent / "Plos One Submission/data/model_summary.csv").set_index("model")
    for (name, support), group in participants.groupby(["model", "evaluation"], sort=False):
        row = dict(model=name, evaluation=support, children=len(group), timestamps=int(group.timestamps.sum()))
        for metric in METRICS:
            mean, low, high = interval(group[metric])
            if support == "common" and name in primary.index and metric in primary.columns:
                assert np.isclose(mean, primary.loc[name, metric], atol=1e-12)
                if metric+"_lo" in primary.columns:
                    low, high = float(primary.loc[name, metric+"_lo"]), float(primary.loc[name, metric+"_hi"])
            row[metric], row[metric+"_lo"], row[metric+"_hi"] = mean, low, high
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "model_summary.csv", index=False)
    common_scores = participants[participants.evaluation == "common"]
    contrasts = []
    for baseline in BASELINES:
        pair = common_scores[common_scores.model == RAW].merge(common_scores[common_scores.model == baseline], on="subject_id", suffixes=("_raw", "_baseline"), validate="one_to_one")
        assert len(pair) == 48
        for metric in ["macro_f1", "segment_f1_50", "macro_mae_min"]:
            differences = pair[metric+"_raw"].to_numpy()-pair[metric+"_baseline"].to_numpy()
            mean, low, high = interval(differences)
            p = float(wilcoxon(differences, alternative="two-sided").pvalue) if np.any(differences) else 1.
            contrasts.append(dict(contrast=f"{RAW} minus {baseline}", endpoint=metric, mean_difference=mean,
                ci_low=low, ci_high=high, p_raw=p, positive_favors="baseline" if metric == "macro_mae_min" else "raw MS-TCN++"))
    comparisons = pd.DataFrame(contrasts)
    comparisons["p_holm_six_exploratory_tests"] = holm(comparisons.p_raw)
    comparisons.to_csv(OUT / "exploratory_paired_comparisons.csv", index=False)
    result = dict(status="PASS", children=48, native_centers=112583, common_centers=110582,
        all_final_weights_verified=True, training_splits_exclude_test_child=True, epoch_and_lr_replay_verified=True,
        reference_labels_fine_labels_and_grids_identical=True, existing_primary_point_estimates_reproduced=True,
        new_comparisons="Exploratory separate six-test family; original paper inference unchanged.",
        context="Raw MS-TCN++ uses 49.82 s receptive field; combined pipeline approximately 50 s, with different raw/feature sampling and supervision.",
        checkpoints=checkpoints)
    helper.write_json(OUT / "validation.json", result)
    lines = ["# Standalone raw-acceleration MS-TCN++ LOSO", "", "All 48 outer fits completed and final weights validated. Every comparison uses the same 110,582 paper timestamps; native results also use exactly 112,583 centers.", "", "## Common-timeline results", "", "| Model | Macro-F1 | Segment F1@50 | Duration MAE (min) |", "|---|---:|---:|---:|"]
    for _, row in summary[summary.evaluation == "common"].iterrows():
        lines.append(f"| {row.model} | {row.macro_f1:.4f} | {row.segment_f1_50:.4f} | {row.macro_mae_min:.4f} |")
    lines += ["", "Paired differences, bootstrap intervals and six-test Holm-adjusted Wilcoxon results are in exploratory_paired_comparisons.csv. Positive duration differences favor the comparator; positive recognition/segmentation differences favor raw MS-TCN++.", "", "This is an exploratory complete-pipeline comparison. Raw MS-TCN++ has no learned encoder; temporal depth was selected to provide about 50 seconds of raw context. It uses dense 50-Hz supervision and training-only axis normalization. These differences should accompany any architectural interpretation. The existing manuscript has not been modified."]
    (OUT / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(summary[["model", "evaluation", "macro_f1", "segment_f1_50", "macro_mae_min"]].to_string(index=False), flush=True)
    print("Standalone LOSO analysis and checkpoint validation: PASS", flush=True)


if __name__ == "__main__":
    main()
