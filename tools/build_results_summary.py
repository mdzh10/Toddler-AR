"""Write results/README.md from the result tables in results/.

Every number in results/README.md is read from a CSV in results/; rerun this script after
changing any of them:

    python tools/build_results_summary.py
"""

from __future__ import annotations

import json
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
    c = read("supporting_data_statistics/evaluation_coverage.csv").iloc[0]
    return "\n\n".join([
        "## 1. Annotated activity and evaluation coverage",
        table(["Group", "Children", "Minutes (%)", "Bouts", "Median bout, s", "Bouts < 5 s (%)"], rows),
        f"The recordings provided {c.annotated_hours_total:.1f} hours of annotated free play "
        f"(median {c.annotated_minutes_median:.2f} min per child; {c.annotated_minutes_min:.2f} to {c.annotated_minutes_max:.2f}). "
        f"The common evaluation timeline of 110,582 timestamps covered {c.represented_percent_of_valid_annotated_time:.2f}% "
        f"of valid annotated time ({c.child_min_percent:.2f}% to {c.child_max_percent:.2f}% across children).",
        source("58_four_class_descriptives/four_class_summary.csv", "58_four_class_descriptives/fine_code_support.csv",
               "supporting_data_statistics/evaluation_coverage.csv")])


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


def section_pairwise() -> str:
    f = read("supporting_data_statistics/friedman_tests.csv")
    labels = {"macro_f1": "Macro-F1", "segment_f1_50": "F1@50", "edit": "Edit", "macro_mae_min": "Duration MAE, min",
              "mvpa_abs_err_min_per_h": "MVPA error, min/h"}
    friedman = [[labels[r.endpoint], f"{r.chi2:.1f}", int(r.df), f"{r.p:.2g}", f"{r.kendall_w:.2f}"] for r in f.itertuples()]
    p = read("supporting_data_statistics/pairwise_tests.csv")
    pairs = []
    for (first, second), g in p.groupby(["first", "second"], sort=False):
        g = g.set_index("endpoint")
        cells = []
        for endpoint in labels:
            r = g.loc[endpoint]
            fmt = "+.1f" if endpoint == "edit" else ("+.2f" if endpoint == "mvpa_abs_err_min_per_h" else "+.3f")
            q = "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
            cells.append(f"{format(r.mean_difference, fmt)} ({q})")
        pairs.append([f"{NAMES[first]} vs {NAMES[second]}"] + cells)
    return "\n\n".join([
        "## 3. Paired comparisons of the six feature-based and pretrained configurations",
        "Friedman tests across the six configurations (48 children):",
        table(["Endpoint", "Chi-square", "df", "p", "Kendall's W"], friedman),
        "Mean difference between the first and second configuration across children, with the Holm-corrected p "
        "value of a two-sided paired Wilcoxon signed-rank test (Holm correction over the 15 pairs for each endpoint). "
        "Bootstrap intervals and the number of children favoring each configuration are in the source file.",
        table(["Comparison"] + list(labels.values()), pairs),
        "These tests were computed from the published S1 Data with SciPy's default handling of zero differences. "
        "Script 64 uses Pratt's method, which differs only where two configurations give a child identical values; "
        "it changes two non-significant MVPA-error p values (0.670 to 0.708 and 0.583 to 0.606), given in the "
        "`p_holm_pratt` column.",
        source("supporting_data_statistics/friedman_tests.csv", "supporting_data_statistics/pairwise_tests.csv")])


def section_children() -> str:
    c = sort_models(read("supporting_data_statistics/child_level_macro_f1.csv"))
    rows = [[NAMES[r.model], f"{r.median_macro_f1:.3f}", f"{r.q25:.3f} to {r.q75:.3f}", f"{r['min']:.3f} to {r['max']:.3f}",
             int(r["children_at_least_0.70"]), int(r["children_at_least_0.60"]), r.lowest_child]
            for _, r in c.iterrows()]
    k = read("supporting_data_statistics/child_counts_temporal_vs_window.csv").iloc[0]
    return "\n\n".join([
        "## 11. Child-level performance",
        table(["Configuration", "Median macro-F1", "Interquartile range", "Range", "Children ≥ 0.70",
               "Children ≥ 0.60", "Lowest child"], rows),
        f"HARNet5 + MS-TCN++ had higher macro-F1 than standalone pretrained HARNet5 for {int(k.children_favoring_first)} "
        f"children and lower for {int(k.children_favoring_second)}. Child-level results for every configuration are in S1 Data.",
        source("supporting_data_statistics/child_level_macro_f1.csv",
               "supporting_data_statistics/child_counts_temporal_vs_window.csv")])


def section_pretraining() -> str:
    t = read("69_harnet5_pretraining_loso_comparison/paired_pretraining_tests.csv")
    t = t[t.evaluation == "common"]
    rows = [[{"macro_f1": "Macro-F1", "macro_mae_min": "Duration MAE, min"}[r.metric],
             ci(r.benefit_of_pretraining, r.benefit_ci_lo, r.benefit_ci_hi), int(r.children_pretrained_better),
             int(r.children_scratch_better), f"{r.p_holm:.2g}"] for r in t.itertuples()]
    return "\n\n".join([
        "## 4. Effect of pretraining (HARNet5 pretrained versus scratch)",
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
        "## 5. MS-TCN++ on raw acceleration versus the pretrained configurations",
        "Paired differences across children (exploratory; Holm adjustment over these six tests). "
        "For duration MAE, positive differences favor the pretrained configuration.",
        table(["Contrast", "Endpoint", "Mean difference (95% CI)", "Holm-adjusted p"], rows),
        raw_direction_counts(),
        source("149_raw_mstcnpp_four_class_loso/analysis/exploratory_paired_comparisons.csv",
               "149_raw_mstcnpp_four_class_loso/analysis/raw_report_details.json"),
        raw_details()])


def raw_direction_counts() -> str:
    details = json.loads((RES / "149_raw_mstcnpp_four_class_loso/analysis/raw_report_details.json").read_text())
    names = {"macro_f1": "Macro-F1", "segment_f1_50": "F1@50", "macro_mae_min": "Duration MAE"}
    rows = []
    for comparator, outcomes in details["paired_direction_counts"].items():
        for endpoint, counts in outcomes.items():
            rows.append([NAMES[comparator], names[endpoint], counts["raw_better_children"],
                         counts["comparator_better_children"], counts["ties"]])
    return "\n\n".join([
        "Number of children for whom each model was better (for duration MAE, better is lower):",
        table(["Comparator", "Endpoint", "Raw MS-TCN++ better", "Comparator better", "Ties"], rows)])


def raw_details() -> str:
    folder = "149_raw_mstcnpp_four_class_loso/analysis/"
    details = json.loads((RES / folder / "raw_report_details.json").read_text())
    d = read(folder + "raw_duration_by_group.csv").set_index("group").loc[GROUPS]
    rows = [[g, f"{r.observed_minutes:.3f}", f"{r.predicted_minutes:.3f}", ci(r.bias_mean, r.bias_lo, r.bias_hi),
             ci(r.mae_mean, r.mae_lo, r.mae_hi), ci(r.gross_mismatch_mean, r.gross_mismatch_lo, r.gross_mismatch_hi)]
            for g, r in d.iterrows()]
    c = read(folder + "raw_child_mean_confusions.csv").set_index("true_group").loc[GROUPS]
    conf = [[g, int(r.children)] + [f"{r[f'predicted_{p}_percent']:.1f}" for p in GROUPS] for g, r in c.iterrows()]
    f1 = details["child_macro_f1"]
    gross = details["gross_mismatch_mean_per_group_minutes"]
    epochs = details["selected_epochs"]
    epoch_text = ", ".join(f"{e['selected_epoch']}" for e in epochs)
    return "\n\n".join([
        "### Further results of MS-TCN++ on raw acceleration (S1 Appendix)",
        f"On the common timeline the model produced {details['predicted_bouts']:,} predicted bouts against "
        f"{details['reference_bouts']:,} reference bouts. Child-level macro-F1 had a median of {f1['median']:.3f} "
        f"(interquartile range {f1['q25']:.3f} to {f1['q75']:.3f}; range {f1['min']:.3f} to {f1['max']:.3f}). The mean per-group "
        f"gross mismatch (false-positive plus false-negative time) was {ci(gross['mean'], gross['lo'], gross['hi'])} min per child, "
        f"against a net duration MAE of {d.mae_mean.mean():.3f} min. The selected number of training epochs in the five "
        f"development groups was {epoch_text}.",
        "Duration of each group (means across the 48 children, minutes; bias is predicted minus observed; "
        "95% child-bootstrap intervals):",
        table(["Group", "Observed", "Predicted", "Bias (95% CI)", "MAE (95% CI)", "Gross mismatch (95% CI)"], rows),
        "Child-mean prediction rates (%) by annotated group (rows) and predicted group (columns):",
        table(["Annotated group", "Children"] + GROUPS, conf),
        source(folder + "raw_duration_by_group.csv", folder + "raw_child_mean_confusions.csv", folder + "raw_report_details.json")])


def section_classes() -> str:
    c = read("74_four_class_loso_error_analysis/class_metrics.csv")
    rows = []
    for model, part in sort_models(c).groupby("model", sort=False):
        part = part.set_index("class_name")
        rows.append([NAMES[model]] + [ci(part.loc[g, "f1"], part.loc[g, "f1_ci_lo"], part.loc[g, "f1_ci_hi"]) for g in GROUPS])
    return "\n\n".join([
        "## 6. Class-specific F1",
        "Mean across children in whom the group was observed, with 95% participant-bootstrap intervals "
        "(the raw-acceleration MS-TCN++ is reported in the S1 Appendix).",
        table(["Configuration"] + GROUPS, rows),
        source("74_four_class_loso_error_analysis/class_metrics.csv", "74_four_class_loso_error_analysis/confusion_long.csv"),
        carried_binary()])


def carried_binary() -> str:
    k = sort_models(read("74_four_class_loso_error_analysis/carried_binary_agreement.csv"))
    rows = [[NAMES[r.model], int(r.children), ci(r.kappa, r.kappa_lo, r.kappa_hi),
             ci(100 * r.accuracy, 100 * r.accuracy_lo, 100 * r.accuracy_hi, 1)] for r in k.itertuples()]
    return "\n\n".join([
        "### CARRIED as a binary task",
        "CARRIED scored against all other groups: mean Cohen's kappa and accuracy across the children in whom "
        "CARRIED was observed, with 95% child-bootstrap intervals.",
        table(["Configuration", "Children", "Kappa (95% CI)", "Accuracy, % (95% CI)"], rows),
        source("74_four_class_loso_error_analysis/carried_binary_agreement.csv")])


def section_context() -> str:
    c = read("74_four_class_loso_error_analysis/context_contrasts.csv")
    c = c[c.model == PRIMARY]
    rows = [[r.contrast, f"{100 * r.pooled_first_error_rate:.1f}", f"{100 * r.pooled_second_error_rate:.1f}",
             ci(r.child_class_standardized_difference, r.ci_lo, r.ci_hi), int(r.eligible_children)] for r in c.itertuples()]
    s = json.loads((RES / "74_four_class_loso_error_analysis/summary.json").read_text())
    pct = lambda key: f"{100 * s[key]:.1f}%"
    return "\n\n".join([
        "## 7. Where HARNet5 + MS-TCN++ makes errors",
        f"Timestamps within 1 s of a group boundary were {pct('near_transition_timestamp_fraction')} of the evaluated "
        f"timestamps but {pct('primary_errors_within_1s_fraction')} of the errors. Timestamps whose surrounding 5 s contained "
        f"more than one group were {pct('mixed_5s_timestamp_fraction')} of the timestamps and {pct('primary_errors_in_mixed_5s_fraction')} "
        f"of the errors. At {pct('center_truth_differs_from_5s_majority_fraction')} of the timestamps the reference group differed "
        f"from the majority group of the surrounding 5 s, and {pct('primary_error_matches_5s_majority_when_center_differs')} of the "
        f"errors at these timestamps followed that majority. The {s['models']} configurations other than MS-TCN++ on raw "
        f"acceleration were all wrong at the same {pct('all_models_wrong_timestamp_fraction')} of the timestamps.",
        "Child-mean prediction rates (%) by annotated group (rows) and predicted group (columns), as in Fig 5A:",
        table(["Annotated group"] + GROUPS, primary_confusions()),
        "Error rates (%) in the first versus second condition, and the child-and-class standardized difference.",
        table(["Contrast", "Error, first (%)", "Error, second (%)", "Difference (95% CI)", "Children"], rows),
        source("74_four_class_loso_error_analysis/summary.json",
               "74_four_class_loso_error_analysis/context_contrasts.csv",
               "74_four_class_loso_error_analysis/signal_error_contrasts.csv",
               "74_four_class_loso_error_analysis/fine_activity_confusions.csv")])


def primary_confusions() -> list[list]:
    c = read("74_four_class_loso_error_analysis/confusion_long.csv")
    m = c[c.model == PRIMARY].pivot(index="true_class", columns="predicted_class", values="child_mean_row_rate")
    return [[g] + [f"{100 * m.loc[g, p]:.1f}" for p in GROUPS] for g in GROUPS]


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
    a = sort_models(read("supporting_data_statistics/total_activity_time_error.csv"))
    active = [[NAMES[r.model], ci(r.abs_error_min_per_hour, r.ci_lo, r.ci_hi, 2)] for r in a.itertuples()]
    s = sort_models(read("supporting_data_statistics/short_bouts_and_gross_mismatch.csv"))
    gross = [[NAMES[r.model], f"{r.mean_class_net_absolute_error_minutes:.3f}", f"{r.mean_class_gross_mismatch_minutes:.3f}",
              f"{r.short_reference_minutes:.3f}", f"{r.entirely_missed_short_minutes:.3f}"] for r in s.itertuples()]
    return "\n\n".join([
        "## 8. Duration agreement",
        "For HARNet5 + MS-TCN++; means across 48 children. Bias is predicted minus observed minutes.",
        table(["Group", "Observed, min", "Bias, min (95% CI)", "MAE, min", "MAE, min/h",
               "Error relative to exposure (%)", "95% limits of agreement, min"], rows),
        "Limits of agreement and all duration outcomes for every configuration are in the source files.",
        "Absolute error in total activity time (LPA + MVPA), minutes per evaluated hour:",
        table(["Configuration", "Error, min/h (95% CI)"], active),
        "Net versus gross duration error (mean per group and child, min) and observed time in bouts shorter than 5 s "
        "(min per child), with the part in bouts that were missed entirely:",
        table(["Configuration", "Net error (MAE)", "Gross mismatch (false positive + false negative)",
               "Observed in bouts < 5 s", "In bouts missed entirely"], gross),
        source("88_revision_validation/duration_class_summary.csv",
               "140_retained_temporal_evaluation/analysis/duration_exposure_summary.csv",
               "supporting_data_statistics/total_activity_time_error.csv",
               "supporting_data_statistics/short_bouts_and_gross_mismatch.csv")])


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
        "## 9. Bout recovery and timing",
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
        "## 10. The 23 annotated activities (HARNet5 + MS-TCN++)",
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
        "## 12. Sensitivity to the sampling rate (50 versus 30 Hz)",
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
        "## 13. Window length selected for the feature-based classifiers",
        "Number of the 48 LOSO fits in which each window length was chosen on the development children.",
        table(["Classifier"] + [f"{s} s" for s in pivot.columns], rows),
        source("103_reviewer_reporting/window_selection_counts.csv", "103_reviewer_reporting/window_validation_summary.csv",
               "60_classical_four_class_loso/results/model_window_summary.csv")])


REBUILD = """To rebuild this file, run from the repository root:

```bash
python tools/supporting_data_statistics.py --supporting <folder with S1_Data.csv, S4_Data.zip, S6_Data.zip>
python tools/build_results_summary.py
```"""


SOURCES = """## Where each result in the paper comes from

In the second column, numbers are the analysis scripts in `scripts/` (step 4 of "Reproducing the
analyses" in the main README). Outputs are written to the experiment folders; this folder holds the aggregate tables
under the same names.

| Paper | Produced by | Output |
|---|---|---|
| Table 1, annotated activity | 58 | `58_four_class_descriptives/four_class_summary.csv` |
| Table 2, performance of the eight configurations | 140; 151 for MS-TCN++ on raw acceleration | `140_retained_temporal_evaluation/analysis/model_summary.csv`, `149_raw_mstcnpp_four_class_loso/analysis/model_summary.csv` |
| Table 3, duration agreement | 88, 140 | `88_revision_validation/duration_class_summary.csv`, `140_retained_temporal_evaluation/analysis/duration_exposure_summary.csv` |
| Fig 1 (workflow) and Fig 3 (model architectures) | `paper_tools/render_methods_figures.py` | |
| Fig 2, sensor placement and signals | `paper_tools/render_placement_signals.py` | |
| Fig 4, segmentation | 140; `paper_tools/render_extended_segmentation.py` | `140_retained_temporal_evaluation/analysis/` |
| Fig 5, confusions and errors by context | 74; `paper_tools/render_result_figures.py` | `74_four_class_loso_error_analysis/confusion_long.csv`, `context_contrasts.csv` |
| Errors near group boundaries, in mixed windows and shared by all configurations (Results text) | 74 | `74_four_class_loso_error_analysis/summary.json` |
| CARRIED as a binary task (kappa and accuracy, Results text) | 75 | `74_four_class_loso_error_analysis/carried_binary_agreement.csv` |
| Fig 6, the 23 activities | 80; `paper_tools/render_result_figures.py` | `80_subject_fine_activity_error_analysis/activity_summary.csv` (S2 Data) |
| Fig 7, signal examples | 80; `paper_tools/render_full_context_signals.py` | `80_subject_fine_activity_error_analysis/examples.csv` |
| Fig 8, child-level performance | 140, 80; `paper_tools/render_result_figures.py` | child-level tables (S1 and S2 Data) |
| S1 Appendix: settings and selection | `configs/`; 60, 61, 62, 63, 68, 149 | `configs/*.yaml` |
| S1 Appendix: window selection (Table B, Fig A) | 103 | `103_reviewer_reporting/` |
| S1 Appendix: class metrics | 74 | `74_four_class_loso_error_analysis/class_metrics.csv` |
| S1 Appendix: paired comparisons | `tools/supporting_data_statistics.py` (from S1 Data) | `supporting_data_statistics/pairwise_tests.csv` |
| S1 Appendix: segmentation, timing, bout recovery, exposure | 140 | `140_retained_temporal_evaluation/analysis/` |
| S1 Appendix: durations of every configuration and Bland–Altman plots (Table I, Fig C) | 88; `paper_tools/render_result_figures.py` | `88_revision_validation/duration_class_summary.csv` (S4 Data) |
| S1 Appendix: activities and children (Table C, Figs B and D) | 80; `paper_tools/render_result_figures.py`, `paper_tools/render_seven_configuration_figures.py` | `80_subject_fine_activity_error_analysis/activity_summary.csv`; S1 and S2 Data |
| S1 Appendix: spectral example (Fig E) | 80; `paper_tools/render_full_context_signals.py` | `80_subject_fine_activity_error_analysis/examples.csv` |
| S1 Appendix: 30 and 50 Hz | 89, 96 | `96_revision_closure/rate_sensitivity/` |
| S1 Appendix: excluded children | 132 | `132_exclusion_audit/` |
| S1 Appendix: MS-TCN++ on raw acceleration (Tables M and N, text) | 151, 151b | `149_raw_mstcnpp_four_class_loso/analysis/` |"""


FILES = """## Files

| Folder | Contents |
|---|---|
| `58_four_class_descriptives/` | Minutes, bouts and bout durations of the four groups and the 23 activities |
| `60_classical_four_class_loso/results/` | Random forest, LightGBM and XGBoost: results for every window length, selected windows, confusion matrices, recall by activity |
| `61_harnet5_four_class_loso/analysis/` | HARNet5 (pretrained): summary, confusion matrices and recall by activity on the native and common timelines |
| `64_four_class_loso_comparison/` | Feature-based classifiers, HARNet5, HARNet5 + MS-TCN++ and MonoSelfPAB on the common timeline |
| `69_harnet5_pretraining_loso_comparison/` | Pretrained versus scratch HARNet5 |
| `74_four_class_loso_error_analysis/` | Class metrics, confusions, errors by context, signal descriptors of errors, confusions by activity, CARRIED as a binary task (script 75) |
| `80_subject_fine_activity_error_analysis/` | Recognition of the 23 activities |
| `88_revision_validation/` | Duration agreement and pooled metrics |
| `96_revision_closure/` | 30 Hz sensitivity analysis; development search budgets |
| `103_reviewer_reporting/` | Window selection of the feature-based classifiers |
| `132_exclusion_audit/` | Included versus excluded children (synchronization problems) |
| `140_retained_temporal_evaluation/analysis/` | Segment F1, bout recovery and timing, exposure-normalized duration errors |
| `149_raw_mstcnpp_four_class_loso/analysis/` | MS-TCN++ on raw acceleration: summary, comparison with the pretrained configurations, durations, confusions and training epochs (script 151b) |
| `supporting_data_statistics/` | Paired tests, child-level summaries, coverage and duration statistics recomputed from the published S1, S4 and S6 Data |

Only aggregate tables are included. Child-level results are published, with pseudonymous child
codes, as S1–S6 Data with the article.
"""


def main() -> None:
    parts = [
        "# Results\n\nSummary of the results reported in the paper, generated by "
        "`tools/build_results_summary.py` from the tables in this folder. All configurations were "
        "evaluated by leave-one-subject-out cross-validation over 48 children. Sections 3 and 11, and parts of "
        "sections 1 and 8, are recomputed from the published S1, S4 and S6 Data by `tools/supporting_data_statistics.py`.",
        REBUILD,
        section_data(), section_performance(), section_pairwise(), section_pretraining(), section_raw(),
        section_classes(), section_context(), section_duration(), section_bouts(), section_activities(),
        section_children(), section_rate(), section_windows(), SOURCES, FILES]
    (RES / "README.md").write_text("\n\n".join(parts).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {RES / 'README.md'}")


if __name__ == "__main__":
    main()
