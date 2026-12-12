"""Compare the ensemble chosen for the app with the paper's model, endpoint by endpoint.

Chosen ensemble: the geometric mean of the class probabilities of HARNet5 + MS-TCN++, MonoSelfPAB
and MS-TCN++ on raw acceleration (the three temporal configurations). The wide search
(`search_ensembles.py`) found it within 0.0005 macro-F1 of the best subset while being better than
that subset on segment F1@50, duration MAE and edit score, and simpler (no feature-based model).

Reports, on the paper's 110,582 held-out timestamps, paired differences with 95% child-bootstrap
intervals and Wilcoxon tests for every endpoint, class-specific F1, and the duration error of each
group.

    python app/model_selection/compare_chosen.py --project "<folder with the experiment outputs>"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_ensembles as base  # noqa: E402

CHOSEN = [base.PAPER, "MonoSelfPAB", base.RAW]
ENDPOINTS = ["macro_f1", "accuracy", "segment_f1_10", "segment_f1_25", "segment_f1_50", "edit", "macro_mae_min"]
SEED = 20261212


def geometric(probabilities: list[np.ndarray]) -> np.ndarray:
    log = np.mean([np.log(np.clip(p, 1e-9, 1.0)) for p in probabilities], axis=0)
    log -= log.max(1, keepdims=True)
    out = np.exp(log)
    return out / out.sum(1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    script140 = base.load_script_140()
    base.e.ROOT = project
    reference, frames, _ = base.e.inputs()
    raw = pd.read_csv(project / "149_raw_mstcnpp_four_class_loso" / "raw_mstcnpp_loso_oof_predictions.csv")
    raw = reference[base.KEYS + ["y_true"]].merge(raw, on=base.KEYS, how="left", validate="one_to_one",
                                                  suffixes=("", "_raw"))
    assert np.array_equal(raw["y_true"], raw["y_true_raw"])
    frames[base.RAW] = raw
    meta = pd.read_parquet(project / "74_four_class_loso_error_analysis" / "timestamp_context_and_signal.parquet")
    meta = reference[base.KEYS].merge(meta, on=base.KEYS, how="left", validate="one_to_one")
    truth = meta["y_true"].to_numpy(int)
    probability = {m: frames[m][[f"prob_{n}" for n in base.NAMES]].to_numpy(np.float64) for m in CHOSEN}
    predictions = {"paper": probability[base.PAPER].argmax(1),
                   "ensemble": geometric([probability[m] for m in CHOSEN]).argmax(1)}

    index = meta.groupby("subject_id", sort=True).indices
    children = list(index)
    per_child, classes, durations = [], [], []
    for name, prediction in predictions.items():
        for child in children:
            ix = np.sort(index[child])
            frame = meta.iloc[ix].reset_index(drop=True)
            m = script140.metrics(frame, prediction[ix])
            per_child.append({"model": name, "child": child, **{k: m[k] for k in ENDPOINTS}})
            t, p = truth[ix], prediction[ix]
            for k, g in enumerate(base.NAMES):
                tp, fp, fn = np.sum((t == k) & (p == k)), np.sum((t != k) & (p == k)), np.sum((t == k) & (p != k))
                if (t == k).any():
                    classes.append({"model": name, "child": child, "group": g, "f1": 2 * tp / (2 * tp + fp + fn)})
                durations.append({"model": name, "child": child, "group": g,
                                  "signed_error_min": (np.sum(p == k) - np.sum(t == k)) / 120,
                                  "absolute_error_min": abs(np.sum(p == k) - np.sum(t == k)) / 120})
    per_child = pd.DataFrame(per_child)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(children), (10000, len(children)))

    def paired(values_a: np.ndarray, values_b: np.ndarray, lower_is_better: bool = False) -> dict:
        d = values_b - values_a
        draws = boot if len(d) == len(children) else np.random.default_rng(SEED).integers(0, len(d), (10000, len(d)))
        means = d[draws].mean(1)
        return {"paper": values_a.mean(), "ensemble": values_b.mean(), "difference": d.mean(),
                "ci_lo": float(np.quantile(means, 0.025)), "ci_hi": float(np.quantile(means, 0.975)),
                "p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                "children_ensemble_better": int((d < 0).sum() if lower_is_better else (d > 0).sum()),
                "children_paper_better": int((d > 0).sum() if lower_is_better else (d < 0).sum())}

    rows = []
    wide = per_child.pivot(index="child", columns="model")
    for k in ENDPOINTS:
        rows.append({"endpoint": k, **paired(wide[(k, "paper")].to_numpy(), wide[(k, "ensemble")].to_numpy(),
                                             lower_is_better=k == "macro_mae_min")})
    classes = pd.DataFrame(classes)
    for g in base.NAMES:
        c = classes[classes.group == g].pivot(index="child", columns="model", values="f1").dropna()
        rows.append({"endpoint": f"f1_{g}", **paired(c["paper"].to_numpy(), c["ensemble"].to_numpy())})
    durations = pd.DataFrame(durations)
    for g in base.NAMES:
        for kind in ("signed_error_min", "absolute_error_min"):
            c = durations[durations.group == g].pivot(index="child", columns="model", values=kind)
            row = paired(c["paper"].to_numpy(), c["ensemble"].to_numpy(), lower_is_better=kind == "absolute_error_min")
            if kind == "signed_error_min":  # closer to zero is better; counts not meaningful here
                row["children_ensemble_better"] = row["children_paper_better"] = np.nan
            rows.append({"endpoint": f"{kind}_{g}", **row})
    table = pd.DataFrame(rows)
    out = base.OUT
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "chosen_ensemble_vs_paper_model.csv", index=False)
    (out / "chosen_ensemble.json").write_text(json.dumps({
        "members": CHOSEN, "combiner": "geometric mean of class probabilities (renormalized)",
        "children": len(children), "timestamps": int(len(meta)), "bootstrap_seed": SEED}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
