"""Experiment 64: comparison of all four-class LOSO models - classical (Experiment 60: LightGBM, XGBoost,
Random Forest) and deep (Experiment 61 HARNet5, 62 HARNet5 + MS-TCN++, 63 MonoSelfPAB; whichever are complete).

Metric definitions are imported unchanged from scripts/60b_analyze_classical_four_class_loso.py so that every
number is computed exactly as for Experiment 60. Unit of inference: the child (48). One timestamp = 0.5 s.

Two evaluation sets:
  native  - each deep model on the 112,583-timestamp HARNet5 grid (all annotated block centres).
  common  - the 110,582 timestamps on which Experiment 60 is evaluated (15-s block-safe centres); this set is a
            strict subset of the HARNet5 grid, so every model is scored on identical timestamps.
Classical models use the inner-selected window (selected from inner-validation scores only).

Pairwise contrasts: every pair of models, Wilcoxon signed-rank with Holm correction within each metric.

Usage (project root): python scripts/64_compare_four_class_loso.py
Output: 64_four_class_loso_comparison/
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
EXP60 = ROOT / "60_classical_four_class_loso" / "out"
DEEP = {"HARNet5": ROOT / "61_harnet5_four_class_loso" / "harnet5_loso_oof_predictions.csv",
        "HARNet5+MS-TCN++": ROOT / "62_harnet5_mstcnpp_four_class_loso" / "harnet5_mstcnpp_loso_oof_predictions.csv",
        "MonoSelfPAB": ROOT / "63_monoselfpab_four_class_loso" / "monoselfpab_loso_oof_predictions.csv"}
OUT = ROOT / "64_four_class_loso_comparison"
OUT.mkdir(parents=True, exist_ok=True)


def load_deep(name: str, path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"skip {name}: {path} not found")
        return None
    h = pd.read_csv(path)
    if h.subject_id.nunique() != 48 or h.duplicated(["subject_id", "center_sample_50hz"]).any():
        print(f"skip {name}: predictions incomplete ({h.subject_id.nunique()} children) or duplicated")
        return None
    out = pd.DataFrame({
        "model": name, "subject_id": h.subject_id.astype(int), "center_sample": h.center_sample_50hz.astype(int),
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
        cols = list(wide.columns)
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                d = wide[a] - wide[b]
                st = stats.wilcoxon(np.round(d.to_numpy(), 12), zero_method="pratt")
                mean, lo, hi = e60.boot_ci(d)
                ps.append(st.pvalue)
                res["contrasts"].append({"contrast": f"{a} - {b}", "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                                         "p": float(st.pvalue),
                                         "n_first_better": int((d < 0).sum() if lower_better else (d > 0).sum())})
        for c, a in zip(res["contrasts"], e60.holm(ps)):
            c["p_holm"] = float(a)
        out[metric] = res
    return out


def confusion_and_fine(pred: pd.DataFrame, tag: str) -> dict:
    name = pred.model.iloc[0].replace("+", "_")
    cm = pd.crosstab(pd.Categorical(pred.y_true, range(4)), pd.Categorical(pred.y_pred, range(4)), dropna=False)
    cm.index = CLASSES
    cm.columns = CLASSES
    cm.to_csv(OUT / f"confusion_{name}_{tag}.csv")
    rows = []
    for f, h in pred.groupby("fine"):
        rec_child = h.groupby("subject_id").apply(lambda x: np.mean(x.y_pred == x.y_true), include_groups=False)
        wrong = h[h.y_pred != h.y_true].y_pred.value_counts()
        rows.append({"fine": e60.FINE.get(int(f), str(f)), "class": CLASSES[int(h.y_true.iloc[0])],
                     "children": h.subject_id.nunique(), "timestamps": len(h),
                     "recall_pooled": float(np.mean(h.y_pred == h.y_true)), "recall_child_mean": float(rec_child.mean()),
                     "most_common_wrong": CLASSES[int(wrong.index[0])] if len(wrong) else ""})
    pd.DataFrame(rows).sort_values("recall_child_mean").to_csv(OUT / f"fine_code_recall_{name}_{tag}.csv", index=False)
    return cm.values.tolist()


def main() -> None:
    deep = {n: d for n, p in DEEP.items() if (d := load_deep(n, p)) is not None}
    if not deep:
        raise FileNotFoundError("No complete deep-model LOSO predictions found")
    classical = load_classical()
    common_keys = classical[["subject_id", "center_sample"]].drop_duplicates()
    checks = {"deep_models": list(deep), "classical_models": sorted(classical.model.unique()),
              "classical_rows_per_model": classical.groupby("model").size().to_dict(),
              "common_timestamps": int(len(common_keys))}
    ref = classical[classical.model == classical.model.iloc[0]]
    deep_common = {}
    for n, d in deep.items():
        dc = d.merge(common_keys, on=["subject_id", "center_sample"], how="inner")
        if len(dc) != len(common_keys):
            raise AssertionError(f"{n}: Experiment-60 grid is not contained in its grid")
        t = ref.merge(dc[["subject_id", "center_sample", "y_true", "fine"]], on=["subject_id", "center_sample"],
                      suffixes=("_60", "_deep"))
        checks[f"{n}_native_timestamps"] = int(len(d))
        checks[f"{n}_truth_agreement_common"] = float(np.mean(t.y_true_60 == t.y_true_deep))
        checks[f"{n}_fine_agreement_common"] = float(np.mean(t.fine_60 == t.fine_deep))
        deep_common[n] = dc
    native_keys = [set(zip(d.subject_id, d.center_sample)) for d in deep.values()]
    checks["deep_native_grids_identical"] = all(k == native_keys[0] for k in native_keys)
    if not checks["deep_native_grids_identical"]:
        raise AssertionError("Deep models have different native evaluation grids")
    if not all(v == 1.0 for k, v in checks.items() if k.endswith("_agreement_common")):
        raise AssertionError("Deep and classical labels disagree on the common grid")
    reference_keys = set(map(tuple, common_keys.to_numpy()))
    for model, frame in classical.groupby("model"):
        keys = frame[["subject_id", "center_sample"]]
        if keys.duplicated().any() or set(map(tuple, keys.to_numpy())) != reference_keys:
            raise AssertionError(f"{model}: duplicated or different classical evaluation grid")
        aligned = frame.merge(ref[["subject_id", "center_sample", "y_true", "fine"]],
                              on=["subject_id", "center_sample"], validate="one_to_one", suffixes=("", "_ref"))
        if not ((aligned.y_true == aligned.y_true_ref) & (aligned.fine == aligned.fine_ref)).all():
            raise AssertionError(f"{model}: classical truth differs from the reference")
    pm = pd.concat([per_child(pd.concat(list(deep.values()), ignore_index=True), "native"),
                    per_child(pd.concat(list(deep_common.values()) + [classical], ignore_index=True), "common")],
                   ignore_index=True)
    pm.to_csv(OUT / "participant_metrics.csv", index=False)
    sm = summarise(pm)
    sm.to_csv(OUT / "model_summary.csv", index=False)
    inf = inference(pm[pm.evaluation == "common"])
    conf = {n: {"native": confusion_and_fine(deep[n], "native"), "common": confusion_and_fine(deep_common[n], "common")}
            for n in deep}
    status = "PASS" if all(v == 1.0 for k, v in checks.items() if k.endswith("_agreement_common")) else "CHECK"
    json.dump({"status": status, "checks": checks, "inference_common_grid": inf, "pooled_confusion_deep": conf},
              open(OUT / "summary.json", "w"), indent=1, default=float)
    cols = ["model", "evaluation", "children", "macro_mae_min", "macro_mae_min_lo", "macro_mae_min_hi", "macro_f1",
            "macro_f1_lo", "macro_f1_hi", "abs_err_min_SED", "abs_err_min_LPA", "abs_err_min_MVPA",
            "abs_err_min_CARRIED", "mvpa_abs_err_min_per_h", "seg_f1_50", "edit"]
    print(sm[cols].round(3).to_string())
    for metric, v in inf.items():
        print(f"{metric}: Friedman p={v['p']:.2g}, W={v['kendall_W']:.2f}")
        for c in v["contrasts"]:
            print(f"   {c['contrast']:<40} {c['mean_diff']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}] p_holm={c['p_holm']:.2g}")


if __name__ == "__main__":
    main()
