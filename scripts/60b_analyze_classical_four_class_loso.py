"""Experiment 60b: analysis of the four-class LOSO predictions from Experiment 60.

Unit of inference: the child. Each timestamp = 0.5 s of observed time. For each model we analyse
each fixed window (1, 3, 5, 10, 15 s) and the inner-selected window (selected per held-out child
from inner-validation macro-F1 only).
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from toddler_ar.sequence_evaluation import contiguous_blocks, run_length_segments, segment_f1_counts, normalized_edit_score  # noqa

PRED = Path(os.environ.get("EXP60_OUT", ROOT / "out"))
RES = Path(os.environ.get("EXP60_RESULTS", ROOT / "results")); RES.mkdir(parents=True, exist_ok=True)
CLASSES = ["SED", "LPA", "MVPA", "CARRIED"]
STEP = 0.5
B = 10000
RNG = np.random.default_rng(20260860)
FINE = {0: "carried by adult", 1: "climb down", 2: "climb up", 3: "crawl", 5: "held by adult", 6: "jumping", 7: "kneeling",
        8: "lie down", 9: "picked up", 10: "pushed on toy", 11: "ride a ride-on toy", 12: "roll around", 13: "run",
        14: "set down", 15: "sit down (stand to sit)", 16: "sitting", 17: "slide down a surface", 18: "slide down slide",
        19: "squatting", 20: "stand up (sit to stand)", 21: "standing", 22: "supported walking", 23: "walk"}


def f1s(t, p):
    out = {}
    for k, c in enumerate(CLASSES):
        tp = np.sum((t == k) & (p == k)); fp = np.sum((t != k) & (p == k)); fn = np.sum((t == k) & (p != k))
        out[c] = (tp, fp, fn)
    return out


def child_metrics(g):
    g = g.sort_values("center_sample")
    t = g.y_true.values; p = g.y_pred.values
    present = np.unique(t)
    c = f1s(t, p)
    f1 = {k: (0.0 if v[0] == 0 else 2 * v[0] / (2 * v[0] + v[1] + v[2])) for k, v in c.items()}
    row = {"macro_f1": float(np.mean([f1[CLASSES[k]] for k in present])),
           "balanced_accuracy": float(np.mean([np.mean(p[t == k] == k) for k in present])),
           "accuracy": float(np.mean(t == p))}
    for k, cl in enumerate(CLASSES):
        obs = np.sum(t == k) * STEP / 60; est = np.sum(p == k) * STEP / 60
        row[f"obs_min_{cl}"] = obs; row[f"est_min_{cl}"] = est; row[f"err_min_{cl}"] = est - obs
        row[f"abs_err_min_{cl}"] = abs(est - obs); row[f"f1_{cl}"] = f1[cl] if k in present else np.nan
    row["macro_mae_min"] = float(np.mean([row[f"abs_err_min_{cl}"] for cl in CLASSES]))
    row["total_min"] = len(t) * STEP / 60
    row["mvpa_abs_err_min_per_h"] = row["abs_err_min_MVPA"] / (row["total_min"] / 60)
    # sequence metrics
    secs = g.center_sample.values / 50.0
    blocks = contiguous_blocks(secs, STEP)
    ts = run_length_segments(t, blocks); ps = run_length_segments(p, blocks)
    for thr in (0.1, 0.25, 0.5):
        row[f"seg_f1_{int(thr*100)}"] = segment_f1_counts(ts, ps, thr)[3]
    row["edit"] = normalized_edit_score(ts, ps)
    # transition proximity on the grid: within 1 s of a true change inside a block
    near = np.zeros(len(t), bool)
    for s, e in blocks:
        ch = np.flatnonzero(np.diff(t[s:e]) != 0) + s  # change between ch and ch+1
        for x in ch:
            lo = max(s, x - 1); hi = min(e, x + 3)  # timestamps within 1 s of the midpoint boundary
            near[lo:hi] = True
    row["err_near_1s"] = float(np.mean(t[near] != p[near])) if near.any() else np.nan
    row["err_far_1s"] = float(np.mean(t[~near] != p[~near])) if (~near).any() else np.nan
    # short-bout retention: true bouts < 5 s (10 timestamps) with >= half correct
    sb = [seg for seg in ts if seg.length < 10]
    row["n_short_bouts"] = len(sb)
    row["short_bouts_half_correct"] = float(np.mean([np.mean(p[seg.start:seg.stop] == seg.label) >= 0.5 for seg in sb])) if sb else np.nan
    row["car_to_mvpa_rate"] = float(np.mean(p[t == 3] == 2)) if (t == 3).any() else np.nan
    row["mvpa_to_car_rate"] = float(np.mean(p[t == 2] == 3)) if (t == 2).any() else np.nan
    row["mvpa_min_from_carried"] = np.sum((t == 3) & (p == 2)) * STEP / 60
    return row


def boot_ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    files = sorted(PRED.glob("pred_*.parquet"))
    pred = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    logs = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("log_*.csv"))], ignore_index=True)
    # integrity
    checks = {}
    n_children = pred.groupby("model").subject_id.nunique().to_dict(); checks["children_per_model"] = n_children
    support = pred.groupby(["model", "context_s"]).size().unstack().to_dict(); checks["rows_per_model_context"] = support
    sel = pred[pred.context_s == pred.selected_context_s].copy(); sel["context_s"] = "selected"
    allp = pd.concat([pred.assign(context_s=pred.context_s.astype(str)), sel], ignore_index=True)
    rows = []
    for (m, c, s), g in allp.groupby(["model", "context_s", "subject_id"]):
        r = child_metrics(g); r.update(model=m, window=c, subject_id=s); rows.append(r)
    pm = pd.DataFrame(rows); pm.to_csv(RES / "participant_metrics.csv", index=False)
    # summary with CIs
    keys = ["macro_mae_min"] + [f"abs_err_min_{c}" for c in CLASSES] + [f"err_min_{c}" for c in CLASSES] + \
           ["mvpa_abs_err_min_per_h", "macro_f1", "balanced_accuracy", "accuracy"] + [f"f1_{c}" for c in CLASSES] + \
           ["seg_f1_10", "seg_f1_25", "seg_f1_50", "edit", "err_near_1s", "err_far_1s", "short_bouts_half_correct",
            "car_to_mvpa_rate", "mvpa_to_car_rate", "mvpa_min_from_carried"]
    summ = []
    for (m, w), g in pm.groupby(["model", "window"]):
        r = {"model": m, "window": w, "children": g.subject_id.nunique()}
        for k in keys:
            mean, lo, hi = boot_ci(g[k]); r[k] = mean; r[k + "_lo"] = lo; r[k + "_hi"] = hi
        for c in CLASSES:  # Bland-Altman limits
            e = g[f"err_min_{c}"]; r[f"loa_lo_{c}"] = e.mean() - 1.96 * e.std(ddof=1); r[f"loa_hi_{c}"] = e.mean() + 1.96 * e.std(ddof=1)
        summ.append(r)
    sm = pd.DataFrame(summ); sm.to_csv(RES / "model_window_summary.csv", index=False)
    # selected-window distribution
    seldist = logs.drop_duplicates(["model", "subject_id"]).groupby(["model", "selected_context_s"]).size().unstack(fill_value=0)
    seldist.to_csv(RES / "selected_window_counts.csv")
    # pooled confusion (selected)
    conf = {}
    for m, g in sel.groupby("model"):
        cm = pd.crosstab(pd.Categorical(g.y_true, range(4)), pd.Categorical(g.y_pred, range(4)), dropna=False)
        cm.index = CLASSES; cm.columns = CLASSES; cm.to_csv(RES / f"confusion_selected_{m}.csv"); conf[m] = cm.values.tolist()
    # fine-code recall (selected)
    four_of = {}
    fr = []
    for m, g in sel.groupby("model"):
        for f, h in g.groupby("fine"):
            rec_child = h.groupby("subject_id").apply(lambda x: np.mean(x.y_pred == x.y_true), include_groups=False)
            wrong = h[h.y_pred != h.y_true].y_pred.value_counts()
            fr.append({"model": m, "fine": FINE.get(int(f), str(f)), "class": CLASSES[int(h.y_true.iloc[0])],
                       "children": h.subject_id.nunique(), "timestamps": len(h), "recall_pooled": float(np.mean(h.y_pred == h.y_true)),
                       "recall_child_mean": float(rec_child.mean()),
                       "most_common_wrong": CLASSES[int(wrong.index[0])] if len(wrong) else ""})
    pd.DataFrame(fr).to_csv(RES / "fine_code_recall_selected.csv", index=False)
    # inference among classical models on the inner-selected window
    s = pm[pm.window == "selected"]
    inf = {}
    for metric in ["macro_mae_min", "macro_f1"]:
        wide = s.pivot(index="subject_id", columns="model", values=metric).dropna()
        if wide.shape[1] >= 3:
            chi, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
            W = chi / (len(wide) * (wide.shape[1] - 1))
            pairs = [(a, b) for i, a in enumerate(wide.columns) for b in wide.columns[i + 1:]]
            ps, out = [], []
            for a, b in pairs:
                d = wide[a] - wide[b]; st = stats.wilcoxon(wide[a], wide[b], zero_method="pratt")
                mean, lo, hi = boot_ci(d); ps.append(st.pvalue)
                out.append({"contrast": f"{a} - {b}", "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "p": st.pvalue,
                            "n_first_better": int((d < 0).sum()) if metric == "macro_mae_min" else int((d > 0).sum())})
            for o, a in zip(out, holm(ps)): o["p_holm"] = float(a)
            inf[metric] = {"friedman_chi2": float(chi), "df": int(wide.shape[1] - 1), "p": float(p), "kendall_W": float(W),
                           "n": int(len(wide)), "contrasts": out}
    json.dump({"checks": checks, "inference_selected_window": inf, "pooled_confusion_selected": conf},
              open(RES / "summary.json", "w"), indent=1, default=float)
    show = sm[["model", "window", "children", "macro_mae_min", "macro_mae_min_lo", "macro_mae_min_hi", "macro_f1",
               "abs_err_min_SED", "abs_err_min_LPA", "abs_err_min_MVPA", "abs_err_min_CARRIED", "seg_f1_50", "edit"]]
    print(show.round(3).to_string()); print(seldist); print(json.dumps(inf, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
