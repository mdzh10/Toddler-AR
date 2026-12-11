"""Experiment 63: four-class (CARRIED/SED/LPA/MVPA) leave-one-participant-out MonoSelfPAB.

The MonoSelfPAB recipe is reused unchanged from Experiments 37/55/57 (official HUNT4 pretrained
encoder, STFT tokens, prespecified token head, AdamW 3e-5/3e-4, warm-up 5, ReduceLROnPlateau 10,
early stopping 35, refit by replaying the locked epoch count and LR trajectory). Only the outer
protocol changes to LOSO, using exactly the Experiment-61 selection splits (scheme "shared":
held-out child's fold k excluded, fold (k+1) mod 5 = inner validation).

For every held-out child c:
  A. Selection (once per Experiment-61 selection key): fine-tune on inner-training children, select the
     epoch on inner-validation participant macro-F1. The held-out child is never used.
  B. Refit on all 47 development children for the locked epochs with the locked LR trajectory.
  C. Test: after the final checkpoint is saved, predict child c. Raw outputs, no post-processing.
     Predictions are restricted to, and must exactly equal, the Experiment-61 HARNet5 grid.

Usage (project root, tf-torch2):
  python scripts/63_monoselfpab_four_class_loso.py --preflight-only
  python scripts/63_monoselfpab_four_class_loso.py              # all 48 children, resumable
  python scripts/63_monoselfpab_four_class_loso.py --aggregate-only
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "63_monoselfpab_four_class_loso"
EXP61 = PROJECT / "61_harnet5_four_class_loso"
TIMELINE = PROJECT / "57_four_group_onefold" / "data" / "toddler_continuous_50hz_four_group.h5"
OUTER_FOLDS = PROJECT / "03_subject_splits" / "outer_folds.csv"
CLASS_NAMES = ("CARRIED", "SED", "LPA", "MVPA")   # label codes 0..3 of the four-group HDF5
SEED = 20260812                                   # Experiment 57 MonoSelfPAB seed


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


E55 = load_module("experiment55_for_63", PROJECT / "scripts" / "55_fivefold_mono_temporal_ensemble.py")
E37 = E55.E37
E30 = E55.E30


def configure_globals() -> None:
    E37.TIMELINE = TIMELINE
    E37.CLASS_NAMES = CLASS_NAMES
    E37.SEED = SEED
    E55.CLASS_NAMES = CLASS_NAMES
    E55.PROBABILITY_COLUMNS = [f"prob_class_{i}" for i in range(len(CLASS_NAMES))]
    E55.BASE_SEED = SEED
    E30.CLASS_NAMES = CLASS_NAMES
    E30.E29.CLASS_NAMES = CLASS_NAMES


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def outer_folds() -> dict[str, int]:
    frame = pd.read_csv(OUTER_FOLDS)
    return {str(s): int(f) for s, f in zip(frame.subject_id, frame.outer_fold)}


def plan_for(child: str) -> dict[str, Any]:
    folds = outer_folds()
    key = f"group_{folds[child]}"
    split = read_json(EXP61 / "selection" / key / "subject_split.json")
    if split.get("scheme") != "shared":
        raise AssertionError("Experiment 63 expects the Experiment-61 'shared' selection scheme")
    train, val = [str(s) for s in split["inner_train"]], [str(s) for s in split["inner_validation"]]
    development = sorted((s for s in folds if s != child), key=int)
    if child in train or child in val or set(train) & set(val) or not set(train) | set(val) <= set(development):
        raise AssertionError(f"Leakage in plan for child {child}")
    return {"child": child, "key": key, "inner_train": train, "inner_validation": val, "development": development}


def partitioned(records: list[dict[str, Any]], train: set[str], validation: set[str]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        s = str(r["subject_id"])
        part = "train" if s in train else "validation" if s in validation else "unused"
        out.append({**r, "partition": part})
    return out


def head_state() -> dict[str, torch.Tensor]:
    E55.set_seed(SEED)
    return deepcopy(E37.ToddlerTokenHead(classes=len(CLASS_NAMES)).state_dict())


def selection_stage(plan: dict[str, Any]) -> dict[str, Any]:
    sel_dir = OUTPUT / "selection" / plan["key"]
    summary_path = sel_dir / "pretrained" / "training_summary.json"
    if summary_path.exists():
        return read_json(summary_path)
    sel_dir.mkdir(parents=True, exist_ok=True)
    E37.OUTPUT = sel_dir
    records, cache_summary = E37.build_development_cache(plan["inner_train"], plan["inner_validation"])
    write_json(sel_dir / "cache_summary.json", cache_summary)
    part = partitioned(records, set(plan["inner_train"]), set(plan["inner_validation"]))
    E37.CLASS_WEIGHTS = E55.class_weights(part, "train")
    write_json(sel_dir / "subject_split.json", {"key": plan["key"], "inner_train": plan["inner_train"],
                                                "inner_validation": plan["inner_validation"],
                                                "class_weights": E37.CLASS_WEIGHTS.tolist(),
                                                "held_out_children_loaded": False})
    train_loader, val_loader = E55.loaders(part, SEED)
    head = head_state()
    E37.OUTPUT = sel_dir
    result = E37.train_arm("pretrained", part, train_loader, val_loader, head, torch.device("cuda:0"))
    del train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def refit_and_test(plan: dict[str, Any]) -> pd.DataFrame:
    child_dir = OUTPUT / "children" / f"child_{plan['child']}"
    pred_path = child_dir / "predictions_held_out_child.csv"
    if (child_dir / "_COMPLETE").exists() and pred_path.exists():
        return pd.read_csv(pred_path)
    child_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    sel_dir = OUTPUT / "selection" / plan["key"]
    development_cache_dir = child_dir / "development_tokens"
    development_cache_dir.mkdir(exist_ok=True)
    E37.OUTPUT = development_cache_dir
    records, cache_summary = E37.build_development_cache(plan["development"], [])
    write_json(child_dir / "development_cache_summary.json", cache_summary)
    dev = partitioned(records, set(plan["development"]), set())
    if any(str(r["subject_id"]) == plan["child"] and r["partition"] != "unused" for r in dev):
        raise AssertionError("Held-out child in refit data")
    checkpoint, refit = E55.train_mono_refit(dev, SEED, head_state(), sel_dir, child_dir / "mono_refit")
    checkpoint_hash = E55.sha256_file(checkpoint)
    checkpoint_completed_utc = utc_now()
    # ---- the held-out child's tokens and labels are used only below this line ----
    del dev, records
    test_cache_dir = child_dir / "test_tokens"
    test_cache_dir.mkdir(exist_ok=True)
    E37.OUTPUT = test_cache_dir
    test_opened_utc = utc_now()
    test, test_cache_summary = E37.build_development_cache([], [plan["child"]])
    test_cache_summary["outer_test_sensor_arrays_opened"] = True
    write_json(child_dir / "test_cache_summary.json", test_cache_summary)
    model = E55.load_mono_model(checkpoint)
    probability, _ = E55.infer_mono(model, test, "validation", False)
    mono = E55.mono_frame(probability, test)
    mono["subject_id"] = mono["subject_id"].astype(int)
    mono = mono.rename(columns={f"prob_class_{i}": f"prob_{n}" for i, n in enumerate(CLASS_NAMES)})
    reference = pd.read_csv(EXP61 / "children" / f"child_{plan['child']}" / "predictions_held_out_child.csv")
    merged = reference[["subject_id", "block_id", "center_sample_50hz", "timestamp_seconds", "y_true", "fine_label",
                        "window_purity_3s"]].merge(
        mono[["subject_id", "center_sample_50hz", "y_true", "y_pred"] + [f"prob_{n}" for n in CLASS_NAMES]],
        on=["subject_id", "center_sample_50hz"], how="left", suffixes=("", "_mono"), validate="one_to_one")
    if merged["y_pred"].isna().any():
        raise AssertionError(f"Child {plan['child']}: MonoSelfPAB does not cover the Experiment-61 grid")
    if not (merged["y_true"] == merged["y_true_mono"]).all():
        raise AssertionError(f"Child {plan['child']}: truth differs from Experiment 61")
    merged = merged.drop(columns=["y_true_mono"])
    merged["y_pred"] = merged["y_pred"].astype(int)
    merged.sort_values("center_sample_50hz").to_csv(pred_path, index=False)
    write_json(child_dir / "child_summary.json", {
        "status": "PASS", "completed_utc": utc_now(), "child": plan["child"], "selection_key": plan["key"],
        "locked_epoch": refit["locked_epoch"], "development_children": len(plan["development"]),
        "final_checkpoint_sha256": checkpoint_hash, "test_opened_after_checkpoint": True,
        "checkpoint_completed_utc": checkpoint_completed_utc, "test_opened_utc": test_opened_utc,
        "mono_grid_rows_before_alignment": int(len(mono)), "test_timestamps": int(len(merged)),
        "elapsed_seconds": perf_counter() - started})
    (child_dir / "_COMPLETE").write_text(utc_now(), encoding="utf-8")
    checkpoint.unlink()  # 0.8 GB per child; hash recorded above. Delete line to keep final models.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return merged


def aggregate() -> None:
    files = sorted(p for p in OUTPUT.glob("children/child_*/predictions_held_out_child.csv")
                   if (p.parent / "_COMPLETE").exists())
    if not files:
        print("No completed children yet")
        return
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for subject, g in pred.groupby("subject_id"):
        t, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        f1 = []
        for k in np.unique(t):
            tp = np.sum((t == k) & (p == k)); fp = np.sum((t != k) & (p == k)); fn = np.sum((t == k) & (p != k))
            f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        row = {"subject_id": subject, "timestamps": len(g), "macro_f1": float(np.mean(f1))}
        for k, name in enumerate(CLASS_NAMES):
            row[f"abs_err_min_{name}"] = abs(int(np.sum(p == k)) - int(np.sum(t == k))) * 0.5 / 60
        row["macro_mae_min"] = float(np.mean([row[f"abs_err_min_{n}"] for n in CLASS_NAMES]))
        rows.append(row)
    pm = pd.DataFrame(rows)
    pred.to_csv(OUTPUT / "monoselfpab_loso_oof_predictions.csv", index=False)
    pm.to_csv(OUTPUT / "participant_metrics_quick.csv", index=False)
    summary = {"children_complete": int(pm.subject_id.nunique()), "timestamps": int(len(pred)),
               "participant_macro_f1_mean": float(pm.macro_f1.mean()), "macro_mae_min_mean": float(pm.macro_mae_min.mean()),
               **{f"mae_min_{n}": float(pm[f"abs_err_min_{n}"].mean()) for n in CLASS_NAMES},
               "note": "Quick summary only; full analysis in scripts/64_compare_four_class_loso.py."}
    write_json(OUTPUT / "aggregate_summary.json", summary)
    print(json.dumps(summary, indent=1))


def preflight(children: list[str]) -> list[dict[str, Any]]:
    problems = []
    for path in (E37.CHECKPOINT, E37.NORM / "mean.csv", E37.NORM / "std.csv", TIMELINE):
        if not Path(path).exists():
            problems.append(f"missing {path}")
    plans = [plan_for(c) for c in children]
    for c in children:
        if not (EXP61 / "children" / f"child_{c}" / "predictions_held_out_child.csv").exists():
            problems.append(f"Experiment-61 predictions missing for child {c}")
    if problems:
        raise FileNotFoundError("\n".join(problems))
    print(json.dumps({"status": "PASS", "children": len(children), "selection_runs": len({p['key'] for p in plans}),
                      "example_plan": {k: (len(v) if isinstance(v, list) else v) for k, v in plans[0].items()}},
                     indent=1))
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--children", type=str, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    configure_globals()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    children = sorted(outer_folds(), key=int)
    if args.children:
        children = [c.strip() for c in args.children.split(",") if c.strip()]
    if args.aggregate_only:
        aggregate()
        return
    plans = preflight(children)
    if args.preflight_only:
        return
    runtime = E55.configure_runtime()
    write_json(OUTPUT / "environment.json", {"python": sys.version, **runtime, "seed": SEED,
                                             "class_names": list(CLASS_NAMES), "timeline": str(TIMELINE)})
    for plan in plans:
        if (OUTPUT / "children" / f"child_{plan['child']}" / "_COMPLETE").exists():
            print(json.dumps({"child": plan["child"], "status": "already complete"}), flush=True)
            continue
        t0 = perf_counter()
        selection = selection_stage(plan)
        refit_and_test(plan)
        print(json.dumps({"child": plan["child"], "status": "complete", "locked_epoch": selection["best_epoch"],
                          "minutes": round((perf_counter() - t0) / 60, 1)}), flush=True)
    aggregate()


if __name__ == "__main__":
    main()
