"""Test whether an ensemble of the paper's configurations beats HARNet5 + MS-TCN++.

Uses only the saved leave-one-subject-out (LOSO) predictions, so no model is retrained. Every
child's prediction from every configuration comes from models that never saw that child, and so
does their average: the ensembles are evaluated on held-out data exactly like the paper's models
(same 110,582 common timestamps, same per-child metrics from script 140, children weighted equally).

Plan, fixed before looking at any ensemble result
-------------------------------------------------
Candidates: equal-weight means of the class probabilities (prediction = most probable group).

    E1  HARNet5 + MS-TCN++  +  HARNet5 pretrained          (runs on the released weights as they are)
    E2  HARNet5 + MS-TCN++  +  MonoSelfPAB
    E3  HARNet5 + MS-TCN++  +  MS-TCN++ on raw acceleration
    E4  HARNet5 + MS-TCN++  +  MonoSelfPAB  +  MS-TCN++ on raw acceleration
    E5  HARNet5 + MS-TCN++  +  HARNet5 pretrained  +  MonoSelfPAB   (three best of the paper)
    E6  all eight configurations

Reference: HARNet5 + MS-TCN++ alone (the paper's model).
Endpoints: mean child macro-F1 (primary), segment F1@50, duration MAE (min) and edit score.
Comparison with the reference: paired differences across the 48 children with 95% child-bootstrap
intervals (10,000 resamples) and two-sided Wilcoxon signed-rank tests, Holm-adjusted over the six
candidates for each endpoint.
Selection: picking the best of six candidates on the same 48 children is optimistic, so the
choose-the-best procedure is also evaluated by nested leave-one-child-out selection: for each child,
the candidate (or the reference) with the highest mean macro-F1 on the other 47 children is chosen
and scored on the held-out child.

Decision rule: an ensemble replaces HARNet5 + MS-TCN++ in the tool only if
  (1) its macro-F1 gain has a 95% interval above zero and a Holm-adjusted p < 0.05,
  (2) its point estimates for F1@50 and duration MAE are not worse than the reference, and
  (3) the nested-selection estimate of macro-F1 is above the reference.
If several qualify, the one with the highest macro-F1 is chosen; one that runs on the released
weights (E1) is preferred when it is within 0.002 macro-F1 of the best.

Run (needs the study outputs; writes aggregate tables only):

    python app/model_selection/evaluate_ensembles.py --project "<folder with 60_…, 61_…, 62_…, 63_…, 68_…, 74_…, 149_…>"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "src"))
from toddler_ar import error_analysis4 as e  # noqa: E402

NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
KEYS = ["subject_id", "center_sample_50hz"]
PAPER = "HARNet5+MS-TCN++"
RAW = "MS-TCN++ raw XYZ"
ALL = ["RandomForest", "LightGBM", "XGBoost", "HARNet5 scratch", "HARNet5 pretrained", RAW, "MonoSelfPAB", PAPER]
CANDIDATES = {
    "E1": [PAPER, "HARNet5 pretrained"],
    "E2": [PAPER, "MonoSelfPAB"],
    "E3": [PAPER, RAW],
    "E4": [PAPER, "MonoSelfPAB", RAW],
    "E5": [PAPER, "HARNet5 pretrained", "MonoSelfPAB"],
    "E6": ALL,
}
ENDPOINTS = ["macro_f1", "segment_f1_50", "macro_mae_min", "edit"]
HIGHER_IS_BETTER = {"macro_f1": True, "segment_f1_50": True, "macro_mae_min": False, "edit": True}
SEED = 20261211
OUT = Path(__file__).resolve().parent / "results"


def load_script_140():
    spec = importlib.util.spec_from_file_location("script140", REPOSITORY / "scripts" / "140_retained_temporal_evaluation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def bootstrap_ci(values: np.ndarray, index: np.ndarray) -> tuple[float, float]:
    means = values[index].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True, help="folder holding the experiment outputs")
    args = parser.parse_args()
    project = args.project.resolve()
    script140 = load_script_140()

    # Held-out probabilities of the seven configurations on the common timestamps (as in script 74).
    e.ROOT = project
    reference, frames, _ = e.inputs()
    raw = pd.read_csv(project / "149_raw_mstcnpp_four_class_loso" / "raw_mstcnpp_loso_oof_predictions.csv")
    raw = reference[KEYS + ["y_true"]].merge(raw, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_raw"))
    assert raw[[f"prob_{n}" for n in NAMES]].notna().all().all(), "raw MS-TCN++ lacks common timestamps"
    assert np.array_equal(raw["y_true"], raw["y_true_raw"])
    frames[RAW] = raw
    assert set(ALL) <= set(frames), set(ALL) - set(frames)
    probability = {m: frames[m][[f"prob_{n}" for n in NAMES]].to_numpy(np.float64) for m in ALL}

    meta = pd.read_parquet(project / "74_four_class_loso_error_analysis" / "timestamp_context_and_signal.parquet")
    meta = reference[KEYS].merge(meta, on=KEYS, how="left", validate="one_to_one")
    assert len(meta) == 110582 and np.array_equal(meta["y_true"], reference["y_true"])

    configurations = {"reference": [PAPER], **CANDIDATES}
    predictions = {}
    for key, members in configurations.items():
        mean = np.mean([probability[m] for m in members], axis=0)
        predictions[key] = mean.argmax(1)
    for m in ALL:  # the single configurations, for context
        predictions[m] = probability[m].argmax(1)

    groups = meta.groupby("subject_id", sort=True).indices
    children = list(groups)
    rows = []
    for key, prediction in predictions.items():
        for child in children:
            ix = np.sort(groups[child])
            frame = meta.iloc[ix].reset_index(drop=True)
            result = script140.metrics(frame, prediction[ix])
            rows.append({"configuration": key, "child": child, **{k: result[k] for k in ENDPOINTS}})
    per_child = pd.DataFrame(rows)

    # Check: the reference reproduces the paper's primary summary.
    published = pd.read_csv(REPOSITORY / "results" / "140_retained_temporal_evaluation" / "analysis" / "model_summary.csv")
    published = published.set_index("model")
    for k in ENDPOINTS:
        mine = per_child.loc[per_child.configuration == "reference", k].mean()
        assert np.isclose(mine, published.loc[PAPER, k], atol=1e-9), (k, mine, published.loc[PAPER, k])

    table = per_child.pivot(index="child", columns="configuration", values=ENDPOINTS)
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(children), (10000, len(children)))
    summary_rows, paired_rows = [], []
    for key in list(configurations) + ALL:
        row = {"configuration": key, "members": " + ".join(configurations.get(key, [key]))}
        for k in ENDPOINTS:
            values = table[(k, key)].to_numpy()
            lo, hi = bootstrap_ci(values, index)
            row.update({k: values.mean(), f"{k}_lo": lo, f"{k}_hi": hi})
        summary_rows.append(row)
    for k in ENDPOINTS:
        p_values = []
        for key in CANDIDATES:
            d = table[(k, key)].to_numpy() - table[(k, "reference")].to_numpy()
            lo, hi = bootstrap_ci(d, index)
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            p_values.append(p)
            better = int((d > 0).sum() if HIGHER_IS_BETTER[k] else (d < 0).sum())
            worse = int((d < 0).sum() if HIGHER_IS_BETTER[k] else (d > 0).sum())
            paired_rows.append({"configuration": key, "endpoint": k, "mean_difference": d.mean(), "ci_lo": lo,
                                "ci_hi": hi, "p": p, "children_better": better, "children_worse": worse})
        adjusted = holm(np.array(p_values))
        for row, p in zip(paired_rows[-len(CANDIDATES):], adjusted):
            row["p_holm"] = p
    summary = pd.DataFrame(summary_rows)
    paired = pd.DataFrame(paired_rows)

    # Nested leave-one-child-out selection of the best configuration by macro-F1.
    f1 = table["macro_f1"][list(configurations)]
    chosen, nested = [], []
    for child in children:
        others = f1.drop(index=child).mean()
        best = others.idxmax()
        chosen.append(best)
        nested.append({k: table[(k, best)].loc[child] for k in ENDPOINTS})
    nested = pd.DataFrame(nested)
    nested_row = {"configuration": "nested selection", "chosen": json.dumps(pd.Series(chosen).value_counts().to_dict())}
    for k in ENDPOINTS:
        values = nested[k].to_numpy()
        lo, hi = bootstrap_ci(values, index)
        d = values - table[(k, "reference")].to_numpy()
        dlo, dhi = bootstrap_ci(d, index)
        nested_row.update({k: values.mean(), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_difference": d.mean(),
                           f"{k}_difference_lo": dlo, f"{k}_difference_hi": dhi})
    nested_table = pd.DataFrame([nested_row])

    # Decision rule.
    reference_row = summary.set_index("configuration").loc["reference"]
    qualified = []
    for key in CANDIDATES:
        p = paired[(paired.configuration == key)].set_index("endpoint")
        ok = (p.loc["macro_f1", "ci_lo"] > 0 and p.loc["macro_f1", "p_holm"] < 0.05
              and p.loc["segment_f1_50", "mean_difference"] >= 0 and p.loc["macro_mae_min", "mean_difference"] <= 0
              and nested_row["macro_f1"] > reference_row["macro_f1"])
        if ok:
            qualified.append(key)
    decision = "reference"
    if qualified:
        scores = summary.set_index("configuration").loc[qualified, "macro_f1"]
        decision = scores.idxmax()
        if "E1" in qualified and scores.max() - scores["E1"] <= 0.002:
            decision = "E1"

    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "ensemble_summary.csv", index=False)
    paired.to_csv(OUT / "ensemble_vs_paper_model.csv", index=False)
    nested_table.to_csv(OUT / "nested_selection.csv", index=False)
    (OUT / "decision.json").write_text(json.dumps({
        "qualified": qualified, "decision": decision,
        "members": configurations[decision] if decision in configurations else [PAPER],
        "children": len(children), "timestamps": int(len(meta)), "bootstrap_seed": SEED,
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary[["configuration", "macro_f1", "segment_f1_50", "macro_mae_min", "edit"]].round(4).to_string(index=False))
    print(paired.round(4).to_string(index=False))
    print(nested_table.round(4).T.to_string())
    print("qualified:", qualified, "-> decision:", decision)


if __name__ == "__main__":
    main()
