"""Experiment 60c: independent checks of the Experiment-60 LOSO outputs and the 60b summaries.
Uses separate implementations (scikit-learn metrics, direct recomputation) rather than 60b code."""
import json, os, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
PRED = Path(os.environ.get("EXP60_OUT", ROOT / "out")); RES = Path(os.environ.get("EXP60_RESULTS", ROOT / "results"))
INP = Path(os.environ.get("EXP60_INPUTS", ROOT / "inputs"))
FOUR = {0: 3, 9: 3, 14: 3, 16: 0, 5: 0, 8: 0, 10: 0, 21: 1, 7: 1, 19: 1, 20: 1, 15: 1}
checks = {}
pred = pd.concat([pd.read_parquet(f) for f in sorted(PRED.glob("pred_*.parquet"))], ignore_index=True)
logs = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("log_*.csv"))], ignore_index=True)
folds = pd.read_csv(Path(os.environ.get("EXP60_FOLDS", ROOT / "outer_folds.csv")))
z = np.load(INP / "context_3s.npz"); support = pd.DataFrame({"subject_id": z["subject"], "center_sample": z["center"], "y4": z["y4"]})[z["block_safe_15s"]]
checks["models"] = sorted(pred.model.unique())
checks["children_per_model_48"] = bool((pred.groupby("model").subject_id.nunique() == 48).all())
checks["each_model_window_rows_equal_support"] = bool((pred.groupby(["model", "context_s"]).size() == len(support)).all())
key = support.set_index(["subject_id", "center_sample"]).y4
m = pred.set_index(["subject_id", "center_sample"])
checks["truth_matches_export"] = bool((m.y_true.values == key.reindex(m.index).values).all())
checks["truth_matches_fine_mapping"] = bool((pred.y_true == pred.fine.map(lambda f: FOUR.get(int(f), 2))).all())
checks["no_duplicate_rows"] = bool(not pred.duplicated(["model", "subject_id", "context_s", "center_sample"]).any())
pc = pred[[c for c in pred.columns if c.startswith("p_")]].values
checks["probabilities_sum_to_1"] = bool(np.allclose(pc.sum(1), 1, atol=1e-4))
checks["argmax_equals_pred"] = bool((pc.argmax(1) == pred.y_pred.values).all())
# inner validation children never include the test child and never overlap inner-train sizes inconsistently
fold_of = dict(zip(folds.subject_id, folds.outer_fold))
checks["inner_val_size_matches_neighbor_fold"] = bool(all(
    r.inner_val_children == sum(1 for s, f in fold_of.items() if f == (fold_of[r.subject_id] + 1) % 5 and s != r.subject_id)
    and r.inner_train_children + r.inner_val_children == 47 for r in logs.itertuples()))
lg = logs.copy()
best = lg.sort_values(["inner_macro_f1", "context_s"], ascending=[False, True]).groupby(["model", "subject_id"]).context_s.first()
checks["selected_window_reproduces_from_inner_scores"] = bool((lg.drop_duplicates(["model", "subject_id"]).set_index(["model", "subject_id"]).selected_context_s == best).all())
# recompute participant metrics independently and compare with 60b
pm = pd.read_csv(RES / "participant_metrics.csv")
diffs = []
for (mod, w, s), g in pred.assign(window=pred.context_s.astype(str)).groupby(["model", "window", "subject_id"]):
    labels = np.unique(g.y_true)
    f1 = f1_score(g.y_true, g.y_pred, labels=labels, average="macro", zero_division=0)
    err = np.mean([abs((g.y_pred == k).sum() - (g.y_true == k).sum()) * 0.5 / 60 for k in range(4)])
    r = pm[(pm.model == mod) & (pm.window.astype(str) == w) & (pm.subject_id == s)].iloc[0]
    diffs.append((abs(f1 - r.macro_f1), abs(err - r.macro_mae_min)))
diffs = np.array(diffs)
checks["macro_f1_recomputed_max_abs_diff"] = float(diffs[:, 0].max())
checks["macro_mae_recomputed_max_abs_diff"] = float(diffs[:, 1].max())
checks["recomputation_agrees"] = bool(diffs.max() < 1e-9)
sm = pd.read_csv(RES / "model_window_summary.csv")
for mod in checks["models"]:
    sel = pm[(pm.model == mod) & (pm.window == "selected")]
    checks[f"{mod}_selected_summary_matches_mean"] = bool(np.isclose(sel.macro_mae_min.mean(), sm[(sm.model == mod) & (sm.window == "selected")].macro_mae_min.iloc[0]))
passed = all(v for k, v in checks.items() if isinstance(v, bool))
checks["status"] = "PASS" if passed else "FAIL"
json.dump(checks, open(RES / "independent_validation.json", "w"), indent=1, default=float)
print(json.dumps(checks, indent=1, default=float))
