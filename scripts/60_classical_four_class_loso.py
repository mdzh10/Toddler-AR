"""Experiment 60: four-class (SED/LPA/MVPA/CARRIED) leave-one-participant-out evaluation of
LightGBM, XGBoost and Random Forest on the existing Experiment-05 183-feature cache.

Design (fixed before results were seen):
- Outer: 48 folds, each holding out one child.
- Inner: participant-exclusive validation set = the held-out child's neighbouring Experiment-03
  fold among the 47 development children ((outer_fold_of_test_child + 1) mod 5); remaining
  development children are inner-training. Used for (i) boosting early stopping and (ii) window
  selection by inner participant-mean macro-F1 (tie -> shorter window).
- Multicollinearity filter (|Spearman| 0.95, VIF 10) fitted on training rows only, at inner and
  refit stages (existing toddler_ar.multicollinearity code).
- Refit on all 47 children (boosting: inner best iteration), then predict the held-out child once.
- Training rows: block-safe windows of each context at 50% overlap. Evaluation rows: the common
  support on which every context's 15-s window is block-safe (identical timestamps across windows).
- Class weights: balanced inverse frequency capped at 5x mean (as Experiment 05).
- Hyperparameters: Experiment-05 screening parameters for LightGBM; matched settings for XGBoost;
  Random Forest 200 trees, each on a 50% bootstrap sample (for runtime). No per-fold hyperparameter tuning (Experiment 05's TPE step omitted).
Outputs are resumable: one file per (outer child, model).
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("EXP60_PROJECT", ROOT))
sys.path.insert(0, str(PROJECT / "src"))
from toddler_ar.multicollinearity import fit_multicollinearity_filter, apply_feature_filter  # noqa

INPUTS = Path(os.environ.get("EXP60_INPUTS", ROOT / "inputs"))
OUT = Path(os.environ.get("EXP60_OUT", ROOT / "out"))
OUT.mkdir(parents=True, exist_ok=True)
CONTEXTS = [1, 3, 5, 10, 15]
MODELS = os.environ.get("EXP60_MODELS", "LightGBM,XGBoost,RandomForest").split(",")
SEED = 20260812
FS = 50
N_CLASSES = 4
CLASS_NAMES = ["SED", "LPA", "MVPA", "CARRIED"]
THREADS = int(os.environ.get("EXP60_THREADS", os.cpu_count() or 1))
NAMES = tuple(json.load(open(INPUTS / "export_manifest.json"))["feature_names"])

LGB_PARAMS = dict(learning_rate=0.05, n_estimators=1500, num_leaves=31, min_child_samples=30,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, reg_lambda=1.0,
                  max_bin=63, verbosity=-1)
XGB_PARAMS = dict(learning_rate=0.05, n_estimators=1500, max_depth=6, min_child_weight=1.0,
                  subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, max_bin=63,
                  tree_method="hist", eval_metric="mlogloss", early_stopping_rounds=75)
RF_PARAMS = dict(n_estimators=200, max_features="sqrt", min_samples_leaf=3, max_samples=0.5)
EARLY = 75


def load():
    data = {}
    for c in CONTEXTS:
        z = np.load(INPUTS / f"context_{c}s.npz")
        data[c] = {k: z[k] for k in z.files}
    ref = data[CONTEXTS[0]]
    for c in CONTEXTS[1:]:
        assert np.array_equal(ref["subject"], data[c]["subject"]) and np.array_equal(ref["center"], data[c]["center"])
        assert np.array_equal(ref["y4"], data[c]["y4"])
    return data


def train_mask(d, c, subjects):
    hop = c * FS // 2
    in_subj = np.isin(d["subject"], subjects)
    on_grid = np.mod(d["center"] - 375, hop) == 0
    return in_subj & on_grid & d["block_safe"]


def eval_mask(d, subjects):
    return np.isin(d["subject"], subjects) & d["block_safe_15s"]


def weights(y):
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = len(y) / (N_CLASSES * np.maximum(counts, 1.0))
    w = np.minimum(w, 5.0 * np.mean(w))
    return w[y]


def macro_f1(t, p, labels):
    s = []
    for k in labels:
        tp = np.sum((t == k) & (p == k)); fp = np.sum((t != k) & (p == k)); fn = np.sum((t == k) & (p != k))
        s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(s))


def participant_macro_f1(t, p, subj):
    return float(np.mean([macro_f1(t[subj == s], p[subj == s], np.unique(t[subj == s])) for s in np.unique(subj)]))


def make(model, seed, n_iter=None):
    if model == "LightGBM":
        import lightgbm as lgb
        p = dict(LGB_PARAMS); p["n_estimators"] = n_iter or p["n_estimators"]
        return lgb.LGBMClassifier(objective="multiclass", num_class=N_CLASSES, n_jobs=THREADS, random_state=seed, **p)
    if model == "XGBoost":
        import xgboost as xgb
        p = dict(XGB_PARAMS)
        if n_iter:
            p["n_estimators"] = n_iter; p.pop("early_stopping_rounds")
        return xgb.XGBClassifier(objective="multi:softprob", num_class=N_CLASSES, n_jobs=THREADS, random_state=seed, **p)
    if model == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_jobs=THREADS, random_state=seed, **RF_PARAMS)
    raise ValueError(model)


def fit(model, Xtr, ytr, seed, Xva=None, yva=None, n_iter=None):
    m = make(model, seed, n_iter)
    w = weights(ytr)
    if model == "LightGBM" and Xva is not None:
        import lightgbm as lgb
        m.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(EARLY, first_metric_only=True, verbose=False), lgb.log_evaluation(0)])
        return m, int(m.best_iteration_ or LGB_PARAMS["n_estimators"])
    if model == "XGBoost" and Xva is not None:
        m.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
        return m, int(m.best_iteration + 1)
    m.fit(Xtr, ytr, sample_weight=w)
    return m, None


def run_child(data, folds, child, model):
    path = OUT / f"pred_{model}_{child}.parquet"
    if path.exists():
        return "skip"
    t0 = time.time()
    fold_of = dict(zip(folds.subject_id, folds.outer_fold))
    dev = sorted(s for s in folds.subject_id if s != child)
    inner_fold = (fold_of[child] + 1) % 5
    val = [s for s in dev if fold_of[s] == inner_fold]
    tr = [s for s in dev if s not in val]
    rows, log = [], []
    ev_ref = eval_mask(data[CONTEXTS[0]], [child])
    for c in CONTEXTS:
        d = data[c]; seed = SEED + child * 10 + c
        # inner stage
        mtr = train_mask(d, c, tr); mva = eval_mask(d, val)
        sel = fit_multicollinearity_filter(d["X"][mtr], NAMES, correlation_threshold=0.95, vif_threshold=10.0,
                                           near_zero_std=1e-10, max_rows=10_000, seed=seed)
        Xtr = apply_feature_filter(d["X"][mtr], sel); Xva = apply_feature_filter(d["X"][mva], sel)
        m, best = fit(model, Xtr, d["y4"][mtr], seed, Xva, d["y4"][mva])
        pva = m.predict(Xva).astype(int).ravel()
        inner_score = participant_macro_f1(d["y4"][mva], pva, d["subject"][mva])
        # refit on all 47
        mdev = train_mask(d, c, dev)
        sel2 = fit_multicollinearity_filter(d["X"][mdev], NAMES, correlation_threshold=0.95, vif_threshold=10.0,
                                            near_zero_std=1e-10, max_rows=10_000, seed=seed + 1)
        m2, _ = fit(model, apply_feature_filter(d["X"][mdev], sel2), d["y4"][mdev], seed + 1, n_iter=best)
        mte = eval_mask(d, [child]); assert np.array_equal(mte, ev_ref)
        Xte = apply_feature_filter(d["X"][mte], sel2)
        prob = m2.predict_proba(Xte)
        rows.append(pd.DataFrame({"model": model, "subject_id": child, "context_s": c,
                                  "center_sample": d["center"][mte], "fine": d["fine"][mte], "y_true": d["y4"][mte],
                                  "y_pred": prob.argmax(1), **{f"p_{k}": prob[:, i] for i, k in enumerate(CLASS_NAMES)}}))
        log.append({"model": model, "subject_id": child, "context_s": c, "inner_val_children": len(val),
                    "inner_train_children": len(tr), "inner_macro_f1": inner_score, "best_iteration": best,
                    "kept_features_inner": int(len(sel.kept_indices)), "kept_features_refit": int(len(sel2.kept_indices)),
                    "train_rows_refit": int(mdev.sum()), "test_rows": int(mte.sum())})
    lg = pd.DataFrame(log)
    best_c = int(lg.sort_values(["inner_macro_f1", "context_s"], ascending=[False, True]).context_s.iloc[0])
    lg["selected_context_s"] = best_c; lg["seconds"] = time.time() - t0
    out = pd.concat(rows); out["selected_context_s"] = best_c
    lg.to_csv(OUT / f"log_{model}_{child}.csv", index=False)
    out.to_parquet(path, index=False)
    return f"{time.time() - t0:.0f}s selected={best_c}"


def main():
    data = load()
    folds = pd.read_csv(Path(os.environ.get("EXP60_FOLDS", ROOT / "outer_folds.csv")))
    children = sorted(folds.subject_id)
    only = os.environ.get("EXP60_CHILDREN")
    if only:
        children = [int(x) for x in only.split(",")]
    for model in MODELS:
        for child in children:
            print(model, child, run_child(data, folds, child, model), flush=True)


if __name__ == "__main__":
    main()
