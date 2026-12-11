"""Descriptive details of MS-TCN++ on raw acceleration reported in the S1 Appendix.

Written for the public code release. It reads the outputs of scripts 149 and 151 and
reproduces the raw-acceleration results described in the S1 Appendix that are not in
151's own tables:

* activity-group duration estimates on the common timeline (S1 Appendix, raw duration table):
  observed and predicted minutes, bias and MAE with 95% child-bootstrap intervals;
* the mean per-group gross mismatch (false-positive plus false-negative time);
* the numbers of reference and predicted bouts;
* the distribution of child-level macro-F1;
* child-mean confusion percentages;
* how many children favor each model in the paired comparisons;
* the training length selected in each development group.

Intervals use one matrix of 10,000 child resamples (seed 20261027) shared by all outcomes.

    python scripts/151b_raw_mstcnpp_report_details.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = "MS-TCN++ raw XYZ"
GROUPS = ["CARRIED", "SED", "LPA", "MVPA"]
COMPARATORS = ["HARNet5 pretrained", "HARNet5+MS-TCN++"]
SEED = 20261027
REPLICATES = 10000


def interval(values: np.ndarray, index: np.ndarray) -> dict:
    means = values[index].mean(1)
    return {"mean": float(values.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=ROOT, help="folder holding the experiment outputs")
    parser.add_argument("--output", type=Path, default=None, help="default: the 149 analysis folder")
    args = parser.parse_args()
    experiment = args.project / "149_raw_mstcnpp_four_class_loso"
    analysis = experiment / "analysis"
    out = args.output or analysis
    out.mkdir(parents=True, exist_ok=True)

    duration = pd.read_csv(analysis / "class_duration_metrics.csv")
    duration = duration[(duration.model == RAW) & (duration.evaluation == "common")]
    children = sorted(duration.subject_id.unique())
    index = np.random.default_rng(SEED).integers(0, len(children), size=(REPLICATES, len(children)))

    rows = []
    for group in GROUPS:
        g = duration[duration.group == group].set_index("subject_id").loc[children]
        rows.append({"group": group, "children": len(g),
                     "observed_minutes": g.reference_minutes.mean(), "predicted_minutes": g.predicted_minutes.mean(),
                     **{f"bias_{k}": v for k, v in interval(g.signed_error_minutes.to_numpy(), index).items()},
                     **{f"mae_{k}": v for k, v in interval(g.absolute_error_minutes.to_numpy(), index).items()},
                     **{f"gross_mismatch_{k}": v for k, v in interval(g.gross_mismatch_minutes.to_numpy(), index).items()}})
    gross = duration.groupby("subject_id").gross_mismatch_minutes.mean().loc[children].to_numpy()

    metrics = pd.read_csv(analysis / "participant_metrics.csv")
    common = metrics[metrics.evaluation == "common"]
    raw = common[common.model == RAW].set_index("subject_id").loc[children]
    f1 = raw.macro_f1
    paired = {}
    for comparator in COMPARATORS:
        other = common[common.model == comparator].set_index("subject_id").loc[children]
        paired[comparator] = {}
        for endpoint, lower_better in (("macro_f1", False), ("segment_f1_50", False), ("macro_mae_min", True)):
            d = raw[endpoint] - other[endpoint]
            raw_better = (d < 0) if lower_better else (d > 0)
            paired[comparator][endpoint] = {"raw_better_children": int(raw_better.sum()),
                                            "comparator_better_children": int(((d > 0) if lower_better else (d < 0)).sum()),
                                            "ties": int((d == 0).sum())}

    predictions = pd.read_csv(analysis / "common_predictions.csv", usecols=["subject_id", "y_true", "y_pred"])
    confusions = []
    for true, name in enumerate(GROUPS):
        rates = []
        for child, g in predictions[predictions.y_true == true].groupby("subject_id"):
            rates.append(np.bincount(g.y_pred, minlength=4) / len(g))
        rates = 100 * np.mean(rates, axis=0)
        confusions.append({"true_group": name, "children": len(predictions[predictions.y_true == true].subject_id.unique()),
                           **{f"predicted_{GROUPS[k]}_percent": float(rates[k]) for k in range(4)}})

    selection = []
    for path in sorted((experiment / "selection").glob("group_*/selection_summary.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        selection.append({"development_group": record["key"], "selected_epoch": record["locked_epoch"],
                          "completed_epochs": record["completed_epochs"]})

    summary = {
        "children": len(children),
        "reference_bouts": int(raw.reference_bouts.sum()),
        "predicted_bouts": int(raw.predicted_bouts.sum()),
        "gross_mismatch_mean_per_group_minutes": interval(gross, index),
        "child_macro_f1": {"median": float(f1.median()), "q25": float(f1.quantile(.25)), "q75": float(f1.quantile(.75)),
                           "min": float(f1.min()), "max": float(f1.max())},
        "paired_direction_counts": paired,
        "selected_epochs": selection,
        "bootstrap_seed": SEED, "bootstrap_resamples": REPLICATES,
    }
    pd.DataFrame(rows).to_csv(out / "raw_duration_by_group.csv", index=False)
    pd.DataFrame(confusions).to_csv(out / "raw_child_mean_confusions.csv", index=False)
    (out / "raw_report_details.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("reference_bouts", "predicted_bouts", "gross_mismatch_mean_per_group_minutes")}, indent=1))


if __name__ == "__main__":
    main()
