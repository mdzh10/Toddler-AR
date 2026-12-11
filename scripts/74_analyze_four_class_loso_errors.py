"""Class confusions and signal/context associations for the paper's configurations.

Release note: trimmed to the seven configurations reported in the paper (the paper's
eighth, MS-TCN++ on raw acceleration, is analysed in scripts 149-151). The original run
also included exploratory models that are not reported and selected example cases for an
internal report; both were removed. Reported values are unchanged (see
error_analysis4.REPLAY_AFTER).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from toddler_ar import error_analysis4 as e


def signal_error_contrasts(meta, frames, confusion):
    """Within-child, within-fine-activity error/control descriptor comparisons."""
    primary = frames[e.PRIMARY]
    rng = np.random.default_rng(20261019)
    rows, all_groups = [], []
    for true in range(4):
        pairs = confusion[(confusion.model == e.PRIMARY) & (confusion.true_id == true) & (confusion.predicted_id != true)]
        pred = int(pairs.sort_values("child_mean_row_rate", ascending=False).iloc[0].predicted_id)
        base = meta[meta.y_true.eq(true)].copy()
        base["prediction"] = primary.loc[base.index, "y_pred"]
        for descriptor in e.DESCRIPTORS:
            child_effects = []
            for child, g in base.groupby("subject_id"):
                differences = []
                for activity, group in g.groupby("fine_label"):
                    wrong = group[group.prediction.eq(pred)][descriptor].dropna()
                    correct = group[group.prediction.eq(true)][descriptor].dropna()
                    if min(len(wrong), len(correct)) < 5:
                        continue
                    difference = float(wrong.median() - correct.median())
                    differences.append(difference)
                    all_groups.append({"true_class": e.NAMES[true], "confused_as": e.NAMES[pred],
                        "descriptor": descriptor, "subject_id": child, "fine_activity": group.fine_activity.iloc[0],
                        "error_median": wrong.median(), "correct_median": correct.median(),
                        "difference": difference, "error_n": len(wrong), "correct_n": len(correct)})
                if differences:
                    child_effects.append(np.mean(differences))
            mean, lo, hi = e.bootstrap(child_effects, rng)
            rows.append({"true_class": e.NAMES[true], "confused_as": e.NAMES[pred], "descriptor": descriptor,
                "error_minus_correct_median": mean, "ci_lo": lo, "ci_hi": hi,
                "eligible_children": len(child_effects), "minimum_points_per_child_fine_condition": 5,
                "interpretation": "matched descriptive association, not causal feature attribution"})
    return pd.DataFrame(rows), pd.DataFrame(all_groups)


def main():
    e.OUT.mkdir(exist_ok=True)
    reference, frames, sources = e.inputs()
    assert len(frames) == 7
    meta = e.enrich(reference)
    confusion, classes, participant, fine = e.confusion_and_metrics(meta, frames)
    contexts, strata = e.context_contrasts(meta, frames)
    signals, signal_strata = signal_error_contrasts(meta, frames, confusion)
    predictions = np.stack([frame.y_pred.to_numpy(dtype=np.int8) for frame in frames.values()], axis=1)
    probability = np.stack([frame[[f"prob_{n}" for n in e.NAMES]].to_numpy(dtype=np.float32) for frame in frames.values()], axis=1)
    meta["models_wrong"] = np.sum(predictions != meta.y_true.to_numpy()[:, None], axis=1)
    meta["models_agree_with_primary"] = np.sum(predictions == frames[e.PRIMARY].y_pred.to_numpy()[:, None], axis=1)
    metadata_columns = [c for c in meta if not c.startswith("prob_") and c != "y_pred"]
    meta[metadata_columns].to_parquet(e.OUT / "timestamp_context_and_signal.parquet", index=False)
    np.savez(e.OUT / "aligned_model_outputs.npz", predictions=predictions, probabilities=probability,
             model_names=np.asarray(list(frames), dtype=str), subject_id=meta.subject_id.to_numpy(),
             centers=meta.center_sample_50hz.to_numpy(), truth=meta.y_true.to_numpy())
    outputs = {"confusion_long.csv": confusion, "class_metrics.csv": classes, "participant_metrics.csv": participant,
        "fine_activity_confusions.csv": fine, "context_contrasts.csv": contexts, "context_contrast_strata.csv": strata,
        "signal_error_contrasts.csv": signals, "signal_error_contrast_strata.csv": signal_strata}
    for filename, frame in outputs.items():
        frame.to_csv(e.OUT / filename, index=False)
    profiles = meta.groupby(["subject_id", "y_true"])[e.DESCRIPTORS + ["above_3g_sample_fraction"]].median().reset_index()
    profiles["class_name"] = profiles.y_true.map(dict(enumerate(e.NAMES)))
    profiles.to_csv(e.OUT / "child_class_signal_profiles.csv", index=False)
    primary = frames[e.PRIMARY]
    wrong = primary.y_pred.ne(meta.y_true)
    initial = participant[participant.model.eq(e.PRIMARY)]
    # The locked published common-grid scores provide an independent alignment check.
    prior = pd.read_csv(ROOT / "64_four_class_loso_comparison/model_summary.csv")
    published = prior[(prior.model == e.PRIMARY) & (prior.evaluation == "common")].iloc[0]
    assert abs(initial.macro_f1.mean() - published.macro_f1) < 1e-12
    sample = {"children": 48, "timestamps": len(meta), "models": len(frames), "primary_model": e.PRIMARY,
        "mean_child_macro_f1": float(initial.macro_f1.mean()), "pooled_primary_error_count": int(wrong.sum()),
        "pooled_primary_error_rate": float(wrong.mean()),
        "near_transition_timestamp_fraction": float(meta.transition_distance_s.le(1).mean()),
        "primary_errors_within_1s_fraction": float(meta.loc[wrong, "transition_distance_s"].le(1).mean()),
        "mixed_5s_timestamp_fraction": float(meta.purity_5s.lt(1 - 1e-12).mean()),
        "primary_errors_in_mixed_5s_fraction": float(meta.loc[wrong, "purity_5s"].lt(1 - 1e-12).mean()),
        "center_truth_differs_from_5s_majority_fraction": float(meta.majority_class_5s.ne(meta.y_true).mean()),
        "primary_error_matches_5s_majority_when_center_differs": float(primary.loc[wrong & meta.majority_class_5s.ne(meta.y_true), "y_pred"].eq(meta.loc[wrong & meta.majority_class_5s.ne(meta.y_true), "majority_class_5s"]).mean()),
        "all_models_wrong_timestamp_fraction": float(meta.models_wrong.eq(len(frames)).mean()),
        "bootstrap_replicates": 10000, "bootstrap_seed": 20261019,
        "uncertainty_unit": "child", "context_contrasts": "within child and true class, >=10 timestamps in both conditions, class-average then child-average",
        "signal_contrasts": "within child and fine activity, >=5 timestamps in error and correct groups, fine-average then child-average",
        "confidence_intervals": "pointwise descriptive paired-child percentile bootstrap, no multiplicity adjustment or causal interpretation",
        "descriptors": "5-s centered windows of canonical unclipped 50-Hz XYZ including gravity; not the complete context of temporal models",
        "four_class_ontology": "locked Experiment 57 behavior-derived groups; five-class parent IDs are not used",
        "posthoc": True, "model_training_or_tuning": False, "completed_utc": datetime.now(timezone.utc).isoformat()}
    e.json_write(e.OUT / "summary.json", sample)
    e.json_write(e.OUT / "prediction_sources.json", sources)
    e.json_write(e.OUT / "analysis_source_manifest.json", {p: e.sha256(ROOT / p) for p in [
        "src/toddler_ar/error_analysis4.py", "scripts/74_analyze_four_class_loso_errors.py",
        "configs/labels.yaml", "scripts/57_prepare_four_group_data.py", "configs/62_harnet5_mstcnpp_four_class_loso.yaml"]})
    e.json_write(e.OUT / "literature_context.json", [
        {"title": "Automatic assessment of infant carrying and holding using at-home wearable recordings", "url": "https://www.nature.com/articles/s41598-024-54536-5", "use": "context for limitations of inferring caregiver contact from actigraphy; separate cohort, not evidence of causes in our recordings"},
        {"title": "Window Size Impact in Human Activity Recognition", "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4029702/", "use": "background for window/transition tradeoffs; local associations and examples are measured independently"}])
    print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    main()
