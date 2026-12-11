"""Experiment 61b: analysis of the four-class HARNet5 LOSO predictions (Experiment 61) and comparison with the
Experiment-60 classical LOSO models.

Metric definitions are imported unchanged from scripts/60b_analyze_classical_four_class_loso.py so that every
number is computed exactly as for Experiment 60. Unit of inference: the child (48). One timestamp = 0.5 s.

Two evaluation sets:
  native  - HARNet5 on its own 112,583-timestamp grid (all annotated block centres).
  common  - the 110,582 timestamps on which Experiment 60 is evaluated (15-s block-safe centres); this set is a
            strict subset of the HARNet5 grid, so every model is scored on identical timestamps.
Classical models use the inner-selected window (selected from inner-validation scores only).

Usage (project root): python scripts/61b_analyze_harnet5_four_class_loso.py
Output: 61_harnet5_four_class_loso/analysis/
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("exp60b", ROOT / "scripts" / "60b_analyze_classical_four_class_loso.py")
e60 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e60)

CLASSES = e60.CLASSES                      # SED, LPA, MVPA, CARRIED (Experiment-60 coding 0..3)
H5_TO_60 = {0: 3, 1: 0, 2: 1, 3: 2}        # Experiment-61 coding: 0 CARRIED, 1 SED, 2 LPA, 3 MVPA
EXP61 = ROOT / "61_harnet5_four_class_loso"
EXP60 = ROOT / "60_classical_four_class_loso" / "out"
OUT = EXP61 / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


def load_harnet() -> pd.DataFrame:
    h = pd.read_csv(EXP61 / "harnet5_loso_oof_predictions.csv")
    if h.subject_id.nunique() != 48 or h.duplicated(["subject_id", "center_sample_50hz"]).any():
        raise AssertionError("Experiment-61 predictions incomplete or duplicated")
    out = pd.DataFrame({
        "model": "HARNet5", "subject_id": h.subject_id.astype(int), "center_sample": h.center_sample_50hz.astype(int),
        "fine": h.fine_label.astype(int), "y_true": h.y_true.map(H5_TO_60).astype(int),
        "y_pred": h.y_pred.map(H5_TO_60).astype(int)})
    for c in CLASSES:
        out[f"p_{c}"] = h[f"prob_{c}"].astype(float)
    return out


def load_classical() -> pd.DataFrame:
    frames = []
    for f in sorted(EXP60.glob("predictions_*.parquet")):
        p = pd.read_parquet(f)
        frames.append(p[p.context_s == p.selected_context_s].drop(columns=["context_s", "selected_context_s"]))
    if not frames:
        raise FileNotFoundError(f"No Experiment-60 predictions in {EXP60}")
    return pd.concat(frames, ignore_index=True)


def per_child(pred: pd.DataFrame, evaluation: str) -> pd.DataFrame:
    rows = []
    for (m, s), g in pred.groupby(["model", "subject_id"]):
        r = e60.child_metrics(g)
        r.update(model=m, evaluation=evaluation, subject_id=s)
        rows.append(r)
    return pd.DataFrame(rows)


KEYS = ["macro_mae_min"] + [f"abs_err_min_{c}" for c in CLASSES] + [f"err_min_{c}" for c in CLASSES] + \
       ["mvpa_abs_err_min_per_h", "macro_f1", "balanced_accuracy", "accuracy"] + [f"f1_{c}" for c in CLASSES] + \
       ["seg_f1_10", "seg_f1_25", "seg_f1_50", "edit", "err_near_1s", "err_far_1s", "short_bouts_half_correct",
        "car_to_mvpa_rate", "mvpa_to_car_rate", "mvpa_min_from_carried"]


def summarise(pm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, ev), g in pm.groupby(["model", "evaluation"]):
        r = {"model": m, "evaluation": ev, "children": g.subject_id.nunique()}
        for k in KEYS:
            mean, lo, hi = e60.boot_ci(g[k])
            r[k], r[k + "_lo"], r[k + "_hi"] = mean, lo, hi
        for c in CLASSES:
            e = g[f"err_min_{c}"]
            r[f"loa_lo_{c}"] = e.mean() - 1.96 * e.std(ddof=1)
            r[f"loa_hi_{c}"] = e.mean() + 1.96 * e.std(ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)


def inference(pm: pd.DataFrame) -> dict:
    out = {}
    for metric in ["macro_mae_min", "macro_f1", "mvpa_abs_err_min_per_h", "seg_f1_50", "edit"]:
        wide = pm.pivot(index="subject_id", columns="model", values=metric).dropna()
        chi, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
        res = {"friedman_chi2": float(chi), "df": int(wide.shape[1] - 1), "p": float(p),
               "kendall_W": float(chi / (len(wide) * (wide.shape[1] - 1))), "n": int(len(wide)), "contrasts": []}
        lower_better = metric in ("macro_mae_min", "mvpa_abs_err_min_per_h")
        ps = []
        for other in [c for c in wide.columns if c != "HARNet5"]:
            d = wide["HARNet5"] - wide[other]
            # Preserve exact duration ties despite floating-point subtraction of minutes.
            st = stats.wilcoxon(np.round(d.to_numpy(), 12), zero_method="pratt")
            mean, lo, hi = e60.boot_ci(d)
            ps.append(st.pvalue)
            res["contrasts"].append({"contrast": f"HARNet5 - {other}", "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                                     "p": float(st.pvalue),
                                     "n_harnet5_better": int((d < 0).sum() if lower_better else (d > 0).sum())})
        for c, a in zip(res["contrasts"], e60.holm(ps)):
            c["p_holm"] = float(a)
        out[metric] = res
    return out


def confusion_and_fine(pred: pd.DataFrame, tag: str) -> dict:
    cm = pd.crosstab(pd.Categorical(pred.y_true, range(4)), pd.Categorical(pred.y_pred, range(4)), dropna=False)
    cm.index = CLASSES
    cm.columns = CLASSES
    cm.to_csv(OUT / f"confusion_HARNet5_{tag}.csv")
    rows = []
    for f, h in pred.groupby("fine"):
        rec_child = h.groupby("subject_id").apply(lambda x: np.mean(x.y_pred == x.y_true), include_groups=False)
        wrong = h[h.y_pred != h.y_true].y_pred.value_counts()
        rows.append({"fine": e60.FINE.get(int(f), str(f)), "class": CLASSES[int(h.y_true.iloc[0])],
                     "children": h.subject_id.nunique(), "timestamps": len(h),
                     "recall_pooled": float(np.mean(h.y_pred == h.y_true)), "recall_child_mean": float(rec_child.mean()),
                     "most_common_wrong": CLASSES[int(wrong.index[0])] if len(wrong) else ""})
    pd.DataFrame(rows).sort_values("recall_child_mean").to_csv(OUT / f"fine_code_recall_HARNet5_{tag}.csv", index=False)
    return cm.values.tolist()


def main() -> None:
    harnet = load_harnet()
    classical = load_classical()
    common_keys = classical[["subject_id", "center_sample"]].drop_duplicates()
    harnet_common = harnet.merge(common_keys, on=["subject_id", "center_sample"], how="inner")
    checks = {
        "harnet_children": int(harnet.subject_id.nunique()), "harnet_timestamps": int(len(harnet)),
        "common_timestamps": int(len(common_keys)), "harnet_on_common": int(len(harnet_common)),
        "common_is_subset_of_harnet_grid": bool(len(harnet_common) == len(common_keys)),
        "classical_models": sorted(classical.model.unique()),
        "classical_rows_per_model": classical.groupby("model").size().to_dict(),
    }
    # truth on the common grid must agree between experiments (same fine-to-four-class mapping)
    t = classical[classical.model == classical.model.iloc[0]].merge(
        harnet_common[["subject_id", "center_sample", "y_true", "fine"]], on=["subject_id", "center_sample"],
        suffixes=("_60", "_61"))
    checks["truth_agreement_common"] = float(np.mean(t.y_true_60 == t.y_true_61))
    checks["fine_agreement_common"] = float(np.mean(t.fine_60 == t.fine_61))
    if not checks["common_is_subset_of_harnet_grid"]:
        raise AssertionError("Experiment-60 grid is not contained in the Experiment-61 grid")
    if checks["truth_agreement_common"] != 1.0 or checks["fine_agreement_common"] != 1.0:
        raise AssertionError("Experiment-60 and Experiment-61 labels disagree on the common grid")
    reference_keys = set(map(tuple, common_keys.to_numpy()))
    for model, frame in classical.groupby("model"):
        keys = frame[["subject_id", "center_sample"]]
        if keys.duplicated().any() or set(map(tuple, keys.to_numpy())) != reference_keys:
            raise AssertionError(f"{model}: duplicated or different classical evaluation grid")
        aligned = frame.merge(harnet_common[["subject_id", "center_sample", "y_true", "fine"]],
                              on=["subject_id", "center_sample"], validate="one_to_one", suffixes=("", "_61"))
        if not ((aligned.y_true == aligned.y_true_61) & (aligned.fine == aligned.fine_61)).all():
            raise AssertionError(f"{model}: labels disagree with HARNet5")

    pm = pd.concat([per_child(harnet, "native"),
                    per_child(pd.concat([harnet_common, classical], ignore_index=True), "common")], ignore_index=True)
    pm.to_csv(OUT / "participant_metrics.csv", index=False)
    sm = summarise(pm)
    sm.to_csv(OUT / "model_summary.csv", index=False)
    inf = inference(pm[pm.evaluation == "common"])
    conf = {"native": confusion_and_fine(harnet, "native"), "common": confusion_and_fine(harnet_common, "common")}
    sel = json.loads((EXP61 / "selection").joinpath("group_0", "selection_summary.json").read_text()) \
        if (EXP61 / "selection" / "group_0" / "selection_summary.json").exists() else {}
    locked = {}
    for f in sorted((EXP61 / "selection").glob("*/selection_summary.json")):
        d = json.loads(f.read_text())
        locked[f.parent.name] = {"locked_epoch": d["locked_epoch"], "epochs_completed": d["epochs_completed"],
                                 "inner_val_macro_f1": d["locked_validation_participant_macro_f1"],
                                 "stop_reason": d["stop_reason"]}
    json.dump({"status": "PASS", "checks": checks, "selection_runs": locked, "inference_common_grid": inf,
               "pooled_confusion_HARNet5": conf, "scheme": sel.get("scheme")},
              open(OUT / "summary.json", "w"), indent=1, default=float)
    cols = ["model", "evaluation", "children", "macro_mae_min", "macro_mae_min_lo", "macro_mae_min_hi", "macro_f1",
            "macro_f1_lo", "macro_f1_hi", "abs_err_min_SED", "abs_err_min_LPA", "abs_err_min_MVPA",
            "abs_err_min_CARRIED", "mvpa_abs_err_min_per_h", "seg_f1_50", "edit"]
    print(sm[cols].round(3).to_string())
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "contrasts"} | {"contrasts": v["contrasts"]}
                      for k, v in inf.items()}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
