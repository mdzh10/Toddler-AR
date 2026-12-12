"""Search for the best ensemble of the paper's eight configurations, with an honest estimate.

`evaluate_ensembles.py` tests six ensembles fixed in advance. This script searches more widely:

* every subset of the eight configurations (255), combined by the arithmetic or the geometric
  mean of the class probabilities (510 equal-weight ensembles), and
* weighted arithmetic means, with weights from {0, 0.5, 1, 1.5, 2} found by coordinate ascent.

Picking the best of hundreds of ensembles on the same 48 children overstates how well the pick
will do on new children. The script therefore evaluates each search strategy by nested
leave-one-child-out selection: for every child, the search is run on the other 47 children only,
and the ensemble it picks is scored on the held-out child. The mean of those held-out scores is
the honest estimate for "search, then use the winner". The ensemble finally recommended is the
winner of the search on all 48 children.

Selection criterion: mean child macro-F1 (the paper's primary endpoint). Segment F1@50, duration
MAE and edit score are reported alongside.

    python app/model_selection/search_ensembles.py --project "<folder with the experiment outputs>"
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_ensembles as base  # noqa: E402

GRID = [0.0, 0.5, 1.0, 1.5, 2.0]
SEED = 20261212


def fast_macro_f1(truth: np.ndarray, prediction: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Macro-F1 of each child (over the groups the child shows), vectorized over children."""
    out = np.empty(len(groups))
    for i, ix in enumerate(groups):
        t, p = truth[ix], prediction[ix]
        cm = np.bincount(4 * t + p, minlength=16).reshape(4, 4)
        support, predicted = cm.sum(1), cm.sum(0)
        denom = support + predicted
        f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(4), where=denom > 0)
        out[i] = f1[support > 0].mean()
    return out


def coordinate_ascent(probs: np.ndarray, truth: np.ndarray, groups: list[np.ndarray], train: np.ndarray,
                      start: np.ndarray, passes: int = 3) -> np.ndarray:
    """Weights maximizing the mean macro-F1 of the `train` children."""
    weights = start.copy()

    def score(w):
        if w.sum() == 0:
            return -1.0
        prediction = np.tensordot(w, probs, axes=1).argmax(1)
        return fast_macro_f1(truth, prediction, [groups[i] for i in train]).mean()

    best = score(weights)
    for _ in range(passes):
        improved = False
        for m in range(len(weights)):
            for value in GRID:
                if value == weights[m]:
                    continue
                trial = weights.copy()
                trial[m] = value
                s = score(trial)
                if s > best + 1e-12:
                    best, weights, improved = s, trial, True
        if not improved:
            break
    return weights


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
    members = base.ALL
    probs = np.stack([frames[m][[f"prob_{n}" for n in base.NAMES]].to_numpy(np.float64) for m in members])
    meta = pd.read_parquet(project / "74_four_class_loso_error_analysis" / "timestamp_context_and_signal.parquet")
    meta = reference[base.KEYS].merge(meta, on=base.KEYS, how="left", validate="one_to_one")
    truth = meta["y_true"].to_numpy(int)
    index = meta.groupby("subject_id", sort=True).indices
    children = list(index)
    groups = [np.sort(index[c]) for c in children]
    child_frames = [meta.iloc[ix].reset_index(drop=True) for ix in groups]

    def full_metrics(prediction: np.ndarray) -> pd.DataFrame:
        rows = [{k: script140.metrics(f, prediction[ix])[k] for k in base.ENDPOINTS}
                for f, ix in zip(child_frames, groups)]
        return pd.DataFrame(rows, index=children)

    # 1. All equal-weight subsets, arithmetic and geometric means. Selection uses macro-F1 (fast);
    #    the slower segment metrics are computed for the ensembles that are picked or listed.
    log_probs = np.log(np.clip(probs, 1e-9, 1.0))
    per_child_f1, predictions, cache = {}, {}, {}
    for size in range(1, len(members) + 1):
        for subset in itertools.combinations(range(len(members)), size):
            for combiner in ("mean", "geometric") if size > 1 else ("mean",):
                stack = probs[list(subset)].mean(0) if combiner == "mean" else log_probs[list(subset)].mean(0)
                key = (combiner, subset)
                predictions[key] = stack.argmax(1).astype(np.int8)
                per_child_f1[key] = fast_macro_f1(truth, predictions[key], groups)

    def metrics_of(key) -> pd.DataFrame:
        if key not in cache:
            cache[key] = full_metrics(predictions[key].astype(int))
        return cache[key]

    paper_key = ("mean", (members.index(base.PAPER),))
    paper = metrics_of(paper_key)
    assert np.allclose(paper["macro_f1"].to_numpy(), per_child_f1[paper_key])
    ranked = sorted(per_child_f1, key=lambda k: -per_child_f1[k].mean())
    listed = ranked[:25] + [k for k in per_child_f1 if len(k[1]) == 1]
    results = []
    for key in dict.fromkeys(listed):
        results.append({"combiner": key[0], "size": len(key[1]), "members": " + ".join(members[i] for i in key[1]),
                        **metrics_of(key).mean().to_dict()})
    table = pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    print("subsets done", flush=True)

    # 2. Nested leave-one-child-out estimate of "pick the best equal-weight subset".
    keys = list(per_child_f1)
    f1 = np.stack([per_child_f1[k] for k in keys])  # (ensembles, children)
    nested_subset, picks = [], []
    for i in range(len(children)):
        others = np.delete(f1, i, axis=1).mean(1)
        best = keys[int(np.argmax(others))]
        picks.append(best)
        nested_subset.append(metrics_of(best).iloc[i].to_dict())
    nested_subset = pd.DataFrame(nested_subset, index=children)

    # 3. Weighted means: coordinate ascent from equal weights on the paper model, nested.
    start = np.zeros(len(members))
    start[members.index(base.PAPER)] = 1.0
    nested_weighted, weight_picks = [], []
    all_children = np.arange(len(children))
    for i in range(len(children)):
        w = coordinate_ascent(probs, truth, groups, np.delete(all_children, i), start)
        weight_picks.append(w)
        prediction = np.tensordot(w, probs, axes=1).argmax(1)
        ix = groups[i]
        nested_weighted.append({k: script140.metrics(child_frames[i], prediction[ix])[k] for k in base.ENDPOINTS})
        print(f"weighted search, child {i + 1}/48", flush=True)
    nested_weighted = pd.DataFrame(nested_weighted, index=children)
    final_weights = coordinate_ascent(probs, truth, groups, all_children, start)
    weighted_full = full_metrics(np.tensordot(final_weights, probs, axes=1).argmax(1))

    # Summaries against the paper model (paired over children).
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(children), (10000, len(children)))

    def compare(name: str, frame: pd.DataFrame) -> dict:
        row = {"strategy": name}
        for k in base.ENDPOINTS:
            v = frame[k].to_numpy()
            d = v - paper[k].to_numpy()
            means = d[boot].mean(1)
            row.update({k: v.mean(), f"{k}_difference": d.mean(), f"{k}_difference_lo": np.quantile(means, 0.025),
                        f"{k}_difference_hi": np.quantile(means, 0.975)})
        return row

    best_subset_key = keys[int(np.argmax(f1.mean(1)))]
    summary = pd.DataFrame([
        compare("paper model (HARNet5 + MS-TCN++)", paper),
        compare(f"best subset on all 48 children (optimistic): {best_subset_key[0]} of "
                + " + ".join(members[i] for i in best_subset_key[1]), metrics_of(best_subset_key)),
        compare("nested: pick the best subset on 47 children", nested_subset),
        compare("weighted mean on all 48 children (optimistic)", weighted_full),
        compare("nested: weighted mean fitted on 47 children", nested_weighted),
    ])
    pick_counts = pd.Series([f"{c}: " + " + ".join(members[i] for i in s) for c, s in picks]).value_counts()
    weights_used = pd.DataFrame(weight_picks, columns=members)

    out = base.OUT
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "all_subsets.csv", index=False)
    summary.to_csv(out / "search_summary.csv", index=False)
    pick_counts.rename_axis("ensemble").rename("children").to_csv(out / "nested_subset_picks.csv")
    weights_used.describe().loc[["mean", "min", "max"]].to_csv(out / "nested_weight_ranges.csv")
    (out / "search_result.json").write_text(json.dumps({
        "best_subset": {"combiner": best_subset_key[0], "members": [members[i] for i in best_subset_key[1]]},
        "weights_on_all_children": dict(zip(members, final_weights.tolist())),
        "selection_criterion": "mean child macro-F1", "children": len(children), "bootstrap_seed": SEED,
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.head(15).round(4).to_string())
    print(summary.round(4).T.to_string())
    print(pick_counts.head(10).to_string())
    print("weights on all children:", dict(zip(members, final_weights)))


if __name__ == "__main__":
    main()
