"""Train the MonoSelfPAB model used by the ensemble of the Toddler Activity Recognition app (needs the study data and a GPU).

The leave-one-subject-out MonoSelfPAB models of the paper (script 63) were deleted after each had
predicted its held-out child (0.8 GB each), so the app's MonoSelfPAB is trained again here with
exactly the paper's recipe (script 63; scripts 37 and 55 for the details):

1. Check: the leave-one-subject-out refit of one child (default: the first child) is repeated and
   its held-out predictions are compared with the saved ones, so we know the recipe reproduces.
2. Release model: one model fitted on all 48 children, replaying the locked number of epochs and
   learning-rate trajectory of the selection fit whose locked epoch is the median of the five
   (all of script 63's refits replay one of these five trajectories).

Run from the analysis project (the folder with scripts/63_monoselfpab_four_class_loso.py), in the
environment used for script 63:

    python <Toddler-AR>/app/model_selection/train_monoselfpab_release.py --project .

Writes <project>/166_monoselfpab_release/: monoselfpab.pt (release weights), check_summary.json and
release_summary.json. Takes a few minutes on one RTX 4090. The GPU settings of the paper's run
(deterministic cuDNN, TF32 matrix products; script 55's configure_runtime) are applied first.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NAMES = ["CARRIED", "SED", "LPA", "MVPA"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_experiment_63(project: Path):
    path = project / "scripts" / "63_monoselfpab_four_class_loso.py"
    spec = importlib.util.spec_from_file_location("experiment63_release", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    module.configure_globals()
    return module


def check_child(m, child: str, out: Path) -> dict:
    """Repeat one leave-one-subject-out refit and compare with the saved held-out predictions."""
    plan = m.plan_for(child)
    sel_dir = m.OUTPUT / "selection" / plan["key"]
    tokens = out / f"check_child_{child}" / "tokens"
    tokens.mkdir(parents=True, exist_ok=True)
    m.E37.OUTPUT = tokens
    records, _ = m.E37.build_development_cache(plan["development"], [])
    development = m.partitioned(records, set(plan["development"]), set())
    checkpoint, refit = m.E55.train_mono_refit(development, m.SEED, m.head_state(), sel_dir,
                                               out / f"check_child_{child}" / "model")
    del development, records
    test, _ = m.E37.build_development_cache([], [child])
    model = m.E55.load_mono_model(checkpoint)
    probability, _ = m.E55.infer_mono(model, test, "validation", False)
    new = m.E55.mono_frame(probability, test).rename(columns={f"prob_class_{i}": f"prob_{n}" for i, n in enumerate(NAMES)})
    saved = pd.read_csv(m.OUTPUT / "children" / f"child_{child}" / "predictions_held_out_child.csv")
    merged = saved.merge(new[["center_sample_50hz"] + [f"prob_{n}" for n in NAMES]], on="center_sample_50hz",
                         how="inner", suffixes=("_saved", "_new"), validate="one_to_one")
    a = merged[[f"prob_{n}_saved" for n in NAMES]].to_numpy()
    b = merged[[f"prob_{n}_new" for n in NAMES]].to_numpy()
    original = json.loads((m.OUTPUT / "children" / f"child_{child}" / "child_summary.json").read_text())
    result = {
        "child_index": 1, "timestamps_compared": int(len(merged)), "saved_timestamps": int(len(saved)),
        "max_abs_probability_difference": float(np.abs(a - b).max()),
        "prediction_agreement": float((a.argmax(1) == b.argmax(1)).mean()),
        "checkpoint_identical_to_paper": sha256(checkpoint) == original["final_checkpoint_sha256"],
        "locked_epoch": int(refit["locked_epoch"]),
    }
    del model
    torch.cuda.empty_cache()
    return result


def train_release(m, out: Path) -> dict:
    epochs = {}
    for group in sorted((m.OUTPUT / "selection").iterdir()):
        summary = json.loads((group / "pretrained" / "training_summary.json").read_text())
        epochs[group.name] = int(summary["best_epoch"])
    ordered = sorted(epochs, key=lambda k: (epochs[k], k))
    key = ordered[len(ordered) // 2]  # median locked epoch
    children = sorted(m.outer_folds(), key=int)
    tokens = out / "release_tokens"
    tokens.mkdir(parents=True, exist_ok=True)
    m.E37.OUTPUT = tokens
    records, _ = m.E37.build_development_cache(children, [])
    development = m.partitioned(records, set(children), set())
    started = time.perf_counter()
    checkpoint, refit = m.E55.train_mono_refit(development, m.SEED, m.head_state(), m.OUTPUT / "selection" / key,
                                               out / "release_model")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    release = out / "monoselfpab.pt"
    torch.save({"format": "toddler-ar-weights-v1", "state_dict": payload["model_state"],
                "locked_epoch": int(refit["locked_epoch"]), "selection_key": key, "children": len(children)}, release)
    mean = np.loadtxt(m.E37.NORM / "mean.csv").astype(float).tolist()
    std = np.loadtxt(m.E37.NORM / "std.csv").astype(float).tolist()
    return {"file": release.name, "sha256": sha256(release), "bytes": release.stat().st_size,
            "selection_key": key, "locked_epoch": int(refit["locked_epoch"]), "locked_epochs_by_group": epochs,
            "children": len(children), "training_seconds": time.perf_counter() - started,
            "stft_normalization": {"mean": mean, "std": std}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    out = project / "166_monoselfpab_release"
    if any(out.rglob("mono_final.pt")):
        raise SystemExit(f"{out} already holds trained models; delete the folder to train again.")
    out.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is needed (the paper's recipe trains with CUDA mixed precision).")
    m = load_experiment_63(project)
    runtime = m.E55.configure_runtime()  # the paper's GPU settings (script 63 calls this before training)
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    if not args.skip_check:
        child = sorted(m.outer_folds(), key=int)[0]
        check = check_child(m, child, out)
        (out / "check_summary.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
        print("check:", json.dumps(check, indent=2), flush=True)
    summary = train_release(m, out)
    (out / "release_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("release:", json.dumps({k: v for k, v in summary.items() if k != "stft_normalization"}, indent=2))


if __name__ == "__main__":
    main()
