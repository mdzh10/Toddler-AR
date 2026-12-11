"""Recompute the paper's child-level statistics from the published supporting data.

Several results in the paper are computed from the child-level tables published with the
article (S1 Data, S4 Data and S6 Data), which use pseudonymous child codes P01-P48. This
script recomputes them, so they can be checked without access to the restricted data:

* Friedman tests and the 15 paired Wilcoxon signed-rank tests with Holm correction among
  the six feature-based and pretrained configurations (S1 Appendix pairwise table);
* the distribution of child-level macro-F1 and the children favoring each HARNet5 variant;
* evaluation coverage and annotated time per child;
* the error in total activity time (LPA + MVPA) per evaluated hour;
* gross mismatch, net duration error and the observed time in bouts shorter than 5 s.

    python tools/supporting_data_statistics.py --supporting <folder with S1_Data.csv, S4_Data.zip, S6_Data.zip>

Outputs are written to results/supporting_data_statistics/. Bootstrap intervals use 10,000
child resamples with a fixed seed; because they are Monte Carlo estimates, endpoints can
differ from the published ones in the last reported digit.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supporting_data_statistics"
SIX = ["HARNet5+MS-TCN++", "HARNet5 pretrained", "MonoSelfPAB", "XGBoost", "LightGBM", "RandomForest"]
ENDPOINTS = {"macro_f1": False, "segment_f1_50": False, "edit": False,
             "macro_mae_min": True, "mvpa_abs_err_min_per_h": True}  # True: lower is better
SEED = 20261211
REPLICATES = 10000


def read_member(archive: Path, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as handle:
        member = next(n for n in handle.namelist() if Path(n).name == name)
        return pd.read_csv(io.BytesIO(handle.read(member)))


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def bootstrap(values, rng) -> tuple[float, float]:
    values = np.asarray(values, float)
    means = values[rng.integers(0, len(values), size=(REPLICATES, len(values)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def paired_tests(s1: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    friedman, pairs = [], []
    for endpoint, lower_better in ENDPOINTS.items():
        wide = s1[s1.model.isin(SIX)].pivot(index="participant", columns="model", values=endpoint)[SIX].dropna()
        chi2, p = stats.friedmanchisquare(*[wide[m] for m in SIX])
        friedman.append({"endpoint": endpoint, "children": len(wide), "configurations": len(SIX),
                         "chi2": chi2, "df": len(SIX) - 1, "p": p,
                         "kendall_w": chi2 / (len(wide) * (len(SIX) - 1))})
        rows = []
        for i, first in enumerate(SIX):
            for second in SIX[i + 1:]:
                d = (wide[first] - wide[second]).to_numpy()
                lo, hi = bootstrap(d, rng)
                better = (d < 0) if lower_better else (d > 0)
                rows.append({"endpoint": endpoint, "first": first, "second": second, "mean_difference": d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "children_first_better": int(better.sum()),
                             "children_second_better": int(((d > 0) if lower_better else (d < 0)).sum()),
                             "p": stats.wilcoxon(np.round(d, 12)).pvalue,
                             "p_pratt": stats.wilcoxon(np.round(d, 12), zero_method="pratt").pvalue})
        for column in ("p", "p_pratt"):
            for row, adjusted in zip(rows, holm([r[column] for r in rows])):
                row[column.replace("p", "p_holm", 1)] = adjusted
        pairs += rows
    return pd.DataFrame(friedman), pd.DataFrame(pairs)


def child_summary(s1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in s1.groupby("model"):
        f1 = g.set_index("participant").macro_f1
        rows.append({"model": model, "children": len(f1), "median_macro_f1": f1.median(),
                     "q25": f1.quantile(.25), "q75": f1.quantile(.75), "min": f1.min(), "max": f1.max(),
                     "children_at_least_0.70": int((f1 >= .70).sum()), "children_at_least_0.60": int((f1 >= .60).sum()),
                     "lowest_child": f1.idxmin()})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--supporting", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    s1 = pd.read_csv(args.supporting / "S1_Data.csv")
    friedman, pairs = paired_tests(s1, rng)
    friedman.to_csv(OUT / "friedman_tests.csv", index=False)
    pairs.to_csv(OUT / "pairwise_tests.csv", index=False)

    children = child_summary(s1)
    others = ["LightGBM", "RandomForest", "XGBoost", "HARNet5 pretrained", "MonoSelfPAB"]
    wide = s1.pivot(index="participant", columns="model", values="macro_f1")
    children["median_across_feature_harnet5_monoselfpab_for_lowest_child"] = [
        float(wide.loc[c, others].median()) for c in children.lowest_child]
    d = wide["HARNet5+MS-TCN++"] - wide["HARNet5 pretrained"]
    children.to_csv(OUT / "child_level_macro_f1.csv", index=False)
    pd.DataFrame([{"comparison": "HARNet5+MS-TCN++ vs HARNet5 pretrained (macro-F1)",
                   "children_favoring_first": int((d > 0).sum()), "children_favoring_second": int((d < 0).sum()),
                   "ties": int((d == 0).sum())}]).to_csv(OUT / "child_counts_temporal_vs_window.csv", index=False)

    coverage = read_member(args.supporting / "S4_Data.zip", "coverage_by_child.csv")
    minutes = coverage.valid_seconds / 60
    pd.DataFrame([{"children": len(coverage),
                   "represented_percent_of_valid_annotated_time": 100 * coverage.represented_seconds.sum() / coverage.valid_seconds.sum(),
                   "child_min_percent": 100 * coverage.represented_fraction.min(),
                   "child_max_percent": 100 * coverage.represented_fraction.max(),
                   "annotated_minutes_median": minutes.median(), "annotated_minutes_min": minutes.min(),
                   "annotated_minutes_max": minutes.max(), "annotated_hours_total": minutes.sum() / 60}]
                 ).to_csv(OUT / "evaluation_coverage.csv", index=False)

    duration = read_member(args.supporting / "S6_Data.zip", "duration_child_class_model.csv")
    active = duration[duration.group.isin(["LPA", "MVPA"])].groupby(["model", "participant"]).agg(
        reference=("reference_minutes", "sum"), predicted=("predicted_minutes", "sum"), evaluated=("evaluated_minutes", "first"))
    active["error_min_per_hour"] = (active.predicted - active.reference).abs() / (active.evaluated / 60)
    rows = []
    for model, g in active.groupby(level="model"):
        lo, hi = bootstrap(g.error_min_per_hour, rng)
        rows.append({"model": model, "children": len(g), "abs_error_min_per_hour": g.error_min_per_hour.mean(), "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(OUT / "total_activity_time_error.csv", index=False)

    short = read_member(args.supporting / "S6_Data.zip", "short_bout_duration_and_cancellation.csv")
    short.groupby("model")[["short_reference_minutes", "short_false_negative_minutes", "entirely_missed_short_minutes",
                            "mean_class_net_absolute_error_minutes", "mean_class_gross_mismatch_minutes"]].mean() \
        .reset_index().to_csv(OUT / "short_bouts_and_gross_mismatch.csv", index=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
