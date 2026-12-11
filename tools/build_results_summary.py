"""Write results/RESULTS.md from the result tables in results/.

Every number in RESULTS.md is read from a CSV in results/; rerun this script after
changing any of them:

    python tools/build_results_summary.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

ORDER = ["RandomForest", "LightGBM", "XGBoost", "HARNet5 scratch", "HARNet5 pretrained",
         "MS-TCN++ raw XYZ", "MonoSelfPAB", "HARNet5+MS-TCN++"]
NAMES = {"RandomForest": "Random forest", "LightGBM": "LightGBM", "XGBoost": "XGBoost",
         "HARNet5 scratch": "HARNet5, scratch", "HARNet5 pretrained": "HARNet5, pretrained",
         "MS-TCN++ raw XYZ": "MS-TCN++, raw acceleration", "MonoSelfPAB": "MonoSelfPAB",
         "HARNet5+MS-TCN++": "HARNet5 + MS-TCN++"}
PRIMARY = "HARNet5+MS-TCN++"
GROUPS = ["CARRIED", "SED", "LPA", "MVPA"]


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(RES / path)


def ci(value, lo, hi, digits=3) -> str:
    return f"{value:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def source(*paths: str) -> str:
    return "Source: " + ", ".join(f"[`{p}`]({p})" for p in paths)


def sort_models(frame: pd.DataFrame, column: str = "model") -> pd.DataFrame:
    frame = frame[frame[column].isin(ORDER)].copy()
    frame["_order"] = frame[column].map(ORDER.index)
    return frame.sort_values("_order")


def section_data() -> str:
    d = read("58_four_class_descriptives/four_class_summary.csv").set_index("class").loc[GROUPS]
    rows = [[g, int(r.children_present), f"{r.minutes:.1f} ({r.pct:.1f})", int(r.bouts),
             f"{r.median_bout_s:.2f}", f"{r.pct_bouts_lt5s:.1f}"] for g, r in d.iterrows()]
    return "\n\n".join([
        "## 1. Annotated activity",
        table(["Group", "Children", "Minutes (%)", "Bouts", "Median bout, s", "Bouts < 5 s (%)"], rows),
        source("58_four_class_descriptives/four_class_summary.csv", "58_four_class_descriptives/fine_code_support.csv")])


def section_performance() -> str:
    main = read("140_retained_temporal_evaluation/analysis/model_summary.csv")
    raw = read("149_raw_mstcnpp_four_class_loso/analysis/model_summary.csv")
    raw = raw[(raw.model == "MS-TCN++ raw XYZ") & (raw.evaluation == "common")]
    both = sort_models(pd.concat([main, raw], ignore_index=True))
    rows = [[NAMES[r.model], ci(r.macro_f1, r.macro_f1_lo, r.macro_f1_hi), f"{r.accuracy:.3f}",
             f"{r.segment_f1_10:.3f}", f"{r.segment_f1_25:.3f}", ci(r.segment_f1_50, r.segment_f1_50_lo, r.segment_f1_50_hi),
             f"{r.edit:.1f}", ci(r.macro_mae_min, r.macro_mae_min_lo, r.macro_mae_min_hi)] for r in both.itertuples()]
    return "\n\n".join([
        "## 2. Performance of the eight configurations",
        "Means across the 48 held-out children on the same 110,582 timestamps, with 95% "
        "participant-bootstrap intervals. F1@k is segment F1 at an intersection-over-union "
        "threshold of k/100; Edit is the normalized edit score; duration MAE is the mean "
        "absolute error in minutes per group and child.",
        table(["Configuration", "Macro-F1 (95% CI)", "Accuracy", "F1@10", "F1@25", "F1@50 (95% CI)",
               "Edit", "Duration MAE, min (95% CI)"], rows),
        source("140_retained_temporal_evaluation/analysis/model_summary.csv",
               "149_raw_mstcnpp_four_class_loso/analysis/model_summary.csv")])


def section_pretraining() -> str:
    t = read("69_harnet5_pretraining_loso_comparison/paired_pretraining_tests.csv")
    t = t[t.evaluation == "common"]
    rows = [[{"macro_f1": "Macro-F1", "macro_mae_min": "Duration MAE, min"}[r.metric],
             ci(r.benefit_of_pretraining, r.benefit_ci_lo, r.benefit_ci_hi), int(r.children_pretrained_better),
             int(r.children_scratch_better), f"{r.p_holm:.2g}"] for r in t.itertuples()]
    return "\n\n".join([
        "## 3. Effect of pretraining (HARNet5 pretrained versus scratch)",
        "Benefit of pretraining (positive favors the pretrained network), paired over children.",
        table(["Endpoint", "Benefit (95% CI)", "Children better with pretraining", "Children better from scratch",
               "Holm-adjusted p"], rows),
        source("69_harnet5_pretraining_loso_comparison/paired_pretraining_tests.csv",
               "69_harnet5_pretraining_loso_comparison/model_summary.csv")])


def section_raw() -> str:
    t = read("149_raw_mstcnpp_four_class_loso/analysis/exploratory_paired_comparisons.csv")
    names = {"macro_f1": "Macro-F1", "segment_f1_50": "F1@50", "macro_mae_min": "Duration MAE, min"}
    rows = [[r.contrast.replace("MS-TCN++ raw XYZ", "Raw MS-TCN++").replace("HARNet5+MS-TCN++", "HARNet5 + MS-TCN++"),
             names[r.endpoint], ci(r.mean_difference, r.ci_low, r.ci_high, 4), f"{r.p_holm_six_exploratory_tests:.2g}"]
            for r in t.itertuples()]
    return "\n\n".join([
        "## 4. MS-TCN++ on raw acceleration versus the pretrained configurations",
        "Paired differences across children (exploratory; Holm adjustment over these six tests). "
        "For duration MAE, positive differences favor the pretrained configuration.",
        table(["Contrast", "Endpoint", "Mean difference (95% CI)", "Holm-adjusted p"], rows),
        source("149_raw_mstcnpp_four_class_loso/analysis/exploratory_paired_comparisons.csv")])


def section_classes() -> str:
    c = read("74_four_class_loso_error_analysis/class_metrics.csv")
    rows = []
    for model, part in sort_models(c).groupby("model", sort=False):
        part = part.set_index("class_name")
        rows.append([NAMES[model]] + [ci(part.loc[g, "f1"], part.loc[g, "f1_ci_lo"], part.loc[g, "f1_ci_hi"]) for g in GROUPS])
    return "\n\n".join([
        "## 5. Class-specific F1",
        "Mean across children in whom the group was observed, with 95% participant-bootstrap intervals "
        "(the raw-acceleration MS-TCN++ is reported in the S1 Appendix).",
        table(["Configuration"] + GROUPS, rows),
        source("74_four_class_loso_error_analysis/class_metrics.csv", "74_four_class_loso_error_analysis/confusion_long.csv")])


def section_context() -> str:
    c = read("74_four_class_loso_error_analysis/context_contrasts.csv")
    c = c[c.model == PRIMARY]
    rows = [[r.contrast, f"{100 * r.pooled_first_error_rate:.1f}", f"{100 * r.pooled_second_error_rate:.1f}",
             ci(r.child_class_standardized_difference, r.ci_lo, r.ci_hi), int(r.eligible_children)] for r in c.itertuples()]
    return "\n\n".join([
        "## 6. Where HARNet5 + MS-TCN++ makes errors",
        "Error rates (%) in the first versus second condition, and the child-and-class standardized difference.",
        table(["Contrast", "Error, first (%)", "Error, second (%)", "Difference (95% CI)", "Children"], rows),
        source("74_four_class_loso_error_analysis/context_contrasts.csv",
               "74_four_class_loso_error_analysis/signal_error_contrasts.csv",
               "74_four_class_loso_error_analysis/fine_activity_confusions.csv")])


def section_duration() -> str:
    d = read("88_revision_validation/duration_class_summary.csv")
    d = d[d.model == PRIMARY].set_index("group").loc[GROUPS]
    e = read("140_retained_temporal_evaluation/analysis/duration_exposure_summary.csv")
    e = e[e.model == PRIMARY].set_index("group").loc[GROUPS]
    rows = [[g, f"{d.loc[g, 'reference_mean_minutes']:.3f}",
             ci(d.loc[g, "signed_error_minutes"], d.loc[g, "signed_error_minutes_lo"], d.loc[g, "signed_error_minutes_hi"]),
             f"{e.loc[g, 'mae_minutes']:.3f}", f"{e.loc[g, 'mae_min_per_hour']:.2f}",
             f"{e.loc[g, 'ratio_sum_absolute_error_to_exposure_percent']:.1f}",
             f"{d.loc[g, 'loa_low_minutes']:.2f} to {d.loc[g, 'loa_high_minutes']:.2f}"] for g in GROUPS]
    return "\n\n".join([
        "## 7. Duration agreement for HARNet5 + MS-TCN++",
        "Means across 48 children. Bias is predicted minus observed minutes.",
        table(["Group", "Observed, min", "Bias, min (95% CI)", "MAE, min", "MAE, min/h",
               "Error relative to exposure (%)", "95% limits of agreement, min"], rows),
        source("88_revision_validation/duration_class_summary.csv",
               "140_retained_temporal_evaluation/analysis/duration_exposure_summary.csv")])


def section_bouts() -> str:
    t = sort_models(read("140_retained_temporal_evaluation/analysis/matched_bout_timing.csv"))
    rows = [[NAMES[r.model], f"{r.match_recall_child_mean:.3f}",
             ci(r.onset_absolute_mean_child_seconds, r.onset_lo, r.onset_hi, 2),
             ci(r.offset_absolute_mean_child_seconds, r.offset_lo, r.offset_hi, 2)] for r in t.itertuples()]
    s = read("140_retained_temporal_evaluation/analysis/bout_duration_strata.csv")
    s = s[s.model == PRIMARY].copy()
    s["_order"] = s.duration_stratum.map({"<2 s": 0, "2-<5 s": 1, "5-<10 s": 2, ">=10 s": 3})
    s = s.sort_values("_order")
    strata = [[r.duration_stratum, int(r.bouts), f"{r.timestamp_recall_child_mean:.3f}",
               f"{r.missed_bout_fraction_child_mean:.3f}", f"{r.fragmented_fraction_child_mean:.3f}",
               f"{r.merged_fraction_child_mean:.3f}"] for r in s.itertuples()]
    return "\n\n".join([
        "## 8. Bout recovery and timing",
        "Matched-bout recall and mean absolute onset and offset errors (s), averaged within and then across children.",
        table(["Configuration", "Matched-bout recall", "Onset error, s (95% CI)", "Offset error, s (95% CI)"], rows),
        "By observed bout duration, for HARNet5 + MS-TCN++ (child means):",
        table(["Bout duration", "Bouts", "Timestamp recall", "Missed", "Fragmented", "Merged"], strata),
        source("140_retained_temporal_evaluation/analysis/matched_bout_timing.csv",
               "140_retained_temporal_evaluation/analysis/bout_duration_strata.csv")])


def section_activities() -> str:
    a = read("80_subject_fine_activity_error_analysis/activity_summary.csv")
    a = a[a.model == PRIMARY].sort_values("supported_child_mean_recall")
    rows = [[r.fine_activity, r.parent_group, int(r.observed_children), int(r.eligible_children_n20),
             "" if pd.isna(r.supported_child_mean_recall) else f"{r.supported_child_mean_recall:.3f}",
             f"{r.pooled_recall:.3f}"] for r in a.itertuples()]
    return "\n\n".join([
        "## 9. The 23 annotated activities (HARNet5 + MS-TCN++)",
        "Recall of the correct activity group for each annotated activity. Child-mean recall uses children "
        "with at least 20 timestamps of the activity.",
        table(["Activity", "Group", "Children observed", "Children with ≥ 20 timestamps",
               "Child-mean recall", "Pooled recall"], rows),
        source("80_subject_fine_activity_error_analysis/activity_summary.csv")])


def section_rate() -> str:
    r = read("96_revision_closure/rate_sensitivity/rate_summary.csv")
    r = r[r.evaluation == "common"]
    arms = {"scratch": "HARNet5, scratch", "pretrained_finetune": "HARNet5, pretrained", "mstcnpp": "HARNet5 + MS-TCN++"}
    rows = []
    for arm, label in arms.items():
        part = r[r.arm == arm].set_index("hz")
        rows.append([label] + [ci(part.loc[h, "macro_f1"], part.loc[h, "macro_f1_lo"], part.loc[h, "macro_f1_hi"]) for h in (50, 30)]
                    + [f"{part.loc[h, 'macro_mae_min']:.3f}" for h in (50, 30)])
    c = read("96_revision_closure/rate_sensitivity/paired_rate_contrasts.csv")
    c = c[(c.evaluation == "common") & (c.metric == "macro_f1")]
    contrasts = [[x.contrast.replace("pretrained_finetune", "HARNet5, pretrained").replace(": scratch", ": HARNet5, scratch")
                  .replace("mstcnpp", "HARNet5 + MS-TCN++"), ci(x.mean_difference, x.ci_lo, x.ci_hi, 4)] for x in c.itertuples()]
    return "\n\n".join([
        "## 10. Sensitivity to the sampling rate (50 versus 30 Hz)",
        table(["Configuration", "Macro-F1, 50 Hz", "Macro-F1, 30 Hz", "Duration MAE, 50 Hz", "Duration MAE, 30 Hz"], rows),
        "Paired macro-F1 contrasts across children:",
        table(["Contrast", "Mean difference (95% CI)"], contrasts),
        source("96_revision_closure/rate_sensitivity/rate_summary.csv",
               "96_revision_closure/rate_sensitivity/paired_rate_contrasts.csv")])


def section_windows() -> str:
    w = read("103_reviewer_reporting/window_selection_counts.csv")
    pivot = w.pivot(index="model", columns="window_seconds", values="selected_fits")
    rows = [[NAMES[m]] + [int(pivot.loc[m, s]) for s in pivot.columns] for m in ["RandomForest", "LightGBM", "XGBoost"]]
    return "\n\n".join([
        "## 11. Window length selected for the feature-based classifiers",
        "Number of the 48 LOSO fits in which each window length was chosen on the development children.",
        table(["Classifier"] + [f"{s} s" for s in pivot.columns], rows),
        source("103_reviewer_reporting/window_selection_counts.csv", "103_reviewer_reporting/window_validation_summary.csv",
               "60_classical_four_class_loso/results/model_window_summary.csv")])


FILES = """## Files

| Folder | Contents |
|---|---|
| `58_four_class_descriptives/` | Minutes, bouts and bout durations of the four groups and the 23 activities |
| `60_classical_four_class_loso/results/` | Random forest, LightGBM and XGBoost: results for every window length, selected windows, confusion matrices, recall by activity |
| `61_harnet5_four_class_loso/analysis/` | HARNet5 (pretrained): summary, confusion matrices and recall by activity on the native and common timelines |
| `64_four_class_loso_comparison/` | Feature-based classifiers, HARNet5, HARNet5 + MS-TCN++ and MonoSelfPAB on the common timeline |
| `69_harnet5_pretraining_loso_comparison/` | Pretrained versus scratch HARNet5 |
| `74_four_class_loso_error_analysis/` | Class metrics, confusions, errors by context, signal descriptors of errors, confusions by activity |
| `80_subject_fine_activity_error_analysis/` | Recognition of the 23 activities |
| `88_revision_validation/` | Duration agreement and pooled metrics |
| `96_revision_closure/` | 30 Hz sensitivity analysis; development search budgets |
| `103_reviewer_reporting/` | Window selection of the feature-based classifiers |
| `132_exclusion_audit/` | Included versus excluded children (synchronization problems) |
| `140_retained_temporal_evaluation/analysis/` | Segment F1, bout recovery and timing, exposure-normalized duration errors |
| `149_raw_mstcnpp_four_class_loso/analysis/` | MS-TCN++ on raw acceleration and its comparison with the pretrained configurations |

Only aggregate tables are included. Child-level results are published, with pseudonymous child
codes, as S1–S6 Data with the article.
"""


def main() -> None:
    parts = [
        "# Results\n\nSummary of the results reported in the paper, generated by "
        "`tools/build_results_summary.py` from the tables in this folder. All configurations were "
        "evaluated by leave-one-subject-out cross-validation over 48 children.",
        section_data(), section_performance(), section_pretraining(), section_raw(), section_classes(),
        section_context(), section_duration(), section_bouts(), section_activities(), section_rate(),
        section_windows(), FILES]
    (RES / "RESULTS.md").write_text("\n\n".join(parts).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {RES / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
