"""Prepare the trained HARNet5 and MS-TCN++ weights for public release.

Run this once on the computer that holds the Experiment 61 and 62 outputs.
It reads the final leave-one-subject-out checkpoints

    61_harnet5_four_class_loso/children/child_<id>/HARNet5_final.pt
    62_harnet5_mstcnpp_four_class_loso/children/child_<id>/mstcnpp_final.pt
    149_raw_mstcnpp_four_class_loso/children/child_<id>/raw_mstcnpp_final.pt   (if present)
    166_monoselfpab_release/monoselfpab.pt                                     (if present; see
        app/model_selection/train_monoselfpab_release.py)

and writes a release folder in which

* only the model parameters are kept (participant identifiers, the lists of
  development children, epochs and other metadata are removed);
* folds are renamed fold_01 ... fold_NN in sorted participant order, so no
  study identifier appears in any file or file name;
* every model is reloaded into a fresh network with strict key matching;
* manifest.json records the architecture, preprocessing and SHA-256 of each file.

Example
-------
python tools/export_release_weights.py --project-root "C:/path/to/analysis" \
    --upstream third_party/ssl-wearables --output weights_release

Zip the output folder and attach it to a GitHub release (or Zenodo record).
Keep the optional --private-mapping file out of the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from toddler_ar.deep_models import BehaviorMSTCNPP  # noqa: E402
from toddler_ar.harnet import AdaptivePooledHaRNet, import_upstream_resnet  # noqa: E402

WEIGHTS_FORMAT = "toddler-ar-weights-v1"
PREFIXES = ("_orig_mod.", "module.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_state(state: dict) -> dict:
    output = {}
    for name, value in state.items():
        for prefix in PREFIXES:
            name = name.removeprefix(prefix)
        output[name] = value.detach().to("cpu").contiguous().clone()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, required=True, help="folder holding the 61_* and 62_* outputs")
    parser.add_argument("--upstream", type=Path, default=REPOSITORY / "third_party" / "ssl-wearables")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-ensemble", action="store_true",
                        help="export only HARNet5 and HARNet5 + MS-TCN++ (skip the raw-acceleration MS-TCN++ and MonoSelfPAB)")
    parser.add_argument("--private-mapping", type=Path, default=None,
                        help="optional CSV linking fold names to study IDs (keep private)")
    args = parser.parse_args()

    config61 = yaml.safe_load((REPOSITORY / "configs" / "61_harnet5_four_class_loso.yaml").read_text(encoding="utf-8"))
    config62 = yaml.safe_load((REPOSITORY / "configs" / "62_harnet5_mstcnpp_four_class_loso.yaml").read_text(encoding="utf-8"))
    class_names = list(config61["model"]["class_names"])
    if class_names != list(config62["model"]["class_names"]):
        raise AssertionError("Class order differs between Experiments 61 and 62")
    data = config61["data"]
    context_seconds = int(data["context_seconds"])
    window = context_seconds * int(data["model_sampling_hz"])
    hop = int(round(float(data["prediction_grid_seconds"]) * int(data["model_sampling_hz"])))
    architecture = {k: v for k, v in config62["model"].items() if k not in ("name", "role", "class_names")}

    harnet_root = args.project_root / str(config61["output_directory"]) / "children"
    mstcn_root = args.project_root / str(config62["output_directory"]) / "children"
    config149 = yaml.safe_load((REPOSITORY / "configs" / "149_raw_mstcnpp_four_class_loso.yaml").read_text(encoding="utf-8"))
    raw_root = args.project_root / str(config149["output_directory"]) / "children"
    raw_architecture = {k: v for k, v in config149["model"].items() if k not in ("name", "class_names")}
    include_raw = raw_root.exists() and not args.no_ensemble
    if include_raw and list(config149["model"]["class_names"]) != class_names:
        raise AssertionError("Class order differs between Experiments 61 and 149")
    mono_release = args.project_root / "166_monoselfpab_release"
    include_mono = (mono_release / "monoselfpab.pt").exists() and not args.no_ensemble
    children = sorted(
        (path.name.removeprefix("child_") for path in harnet_root.glob("child_*") if path.is_dir()),
        key=lambda value: (len(value), value),
    )
    if not children:
        raise FileNotFoundError(f"No child folders under {harnet_root}")

    resnet = import_upstream_resnet(args.upstream)
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    folds, mapping = [], []
    for index, child in enumerate(children, start=1):
        name = f"fold_{index:02d}"
        harnet_file = harnet_root / f"child_{child}" / "HARNet5_final.pt"
        mstcn_file = mstcn_root / f"child_{child}" / "mstcnpp_final.pt"
        for path in (harnet_file, mstcn_file):
            if not path.exists():
                raise FileNotFoundError(path)
        harnet_state = clean_state(torch.load(harnet_file, map_location="cpu", weights_only=False)["model_state"])
        mstcn_state = clean_state(torch.load(mstcn_file, map_location="cpu", weights_only=False)["model_state"])

        harnet = AdaptivePooledHaRNet(resnet(output_size=len(class_names), n_channels=3, is_eva=True,
                                             resnet_version=1, epoch_len=context_seconds))
        harnet.load_state_dict(harnet_state, strict=True)
        BehaviorMSTCNPP(**architecture).load_state_dict(mstcn_state, strict=True)

        fold_dir = args.output / name
        fold_dir.mkdir()
        entry = {"name": name, "index": index}
        for key, state in (("harnet5", harnet_state), ("mstcnpp", mstcn_state)):
            target = fold_dir / f"{key}.pt"
            torch.save({"format": WEIGHTS_FORMAT, "model": key, "fold": name, "state_dict": state}, target)
            entry[key] = {"file": f"{name}/{key}.pt", "sha256": sha256_file(target)}
        if include_raw:
            payload = torch.load(raw_root / f"child_{child}" / "raw_mstcnpp_final.pt", map_location="cpu", weights_only=False)
            if str(payload["child"]) != child:
                raise AssertionError(f"raw MS-TCN++ checkpoint of {name} belongs to another child")
            raw_state = clean_state(payload["model_state"])
            BehaviorMSTCNPP(**raw_architecture).load_state_dict(raw_state, strict=True)
            stats = payload["training_statistics"]
            target = fold_dir / "raw_mstcnpp.pt"
            torch.save({"format": WEIGHTS_FORMAT, "model": "raw_mstcnpp", "fold": name, "state_dict": raw_state,
                        "axis_mean": [float(v) for v in stats["axis_mean"]],
                        "axis_std": [float(v) for v in stats["axis_std"]]}, target)
            entry["raw_mstcnpp"] = {"file": f"{name}/raw_mstcnpp.pt", "sha256": sha256_file(target)}
        folds.append(entry)
        mapping.append({"fold": name, "study_id": child})
        print(f"{name}: exported", flush=True)

    manifest = {
        "format": WEIGHTS_FORMAT,
        "description": "HARNet5 and HARNet5 + MS-TCN++ final models, one pair per leave-one-subject-out fold; "
                       "each pair was trained on the other children only.",
        "class_names": class_names,
        "sampling_hz": int(data["model_sampling_hz"]),
        "window_samples": window,
        "hop_samples": hop,
        "clip_g": float(data["clip_g"]),
        "input_units": "g",
        "harnet5": {
            "upstream_repository": str(config61["upstream"]["repository"]),
            "upstream_commit": str(config61["upstream"]["commit"]),
            "context_seconds": context_seconds,
            "num_classes": len(class_names),
            "embedding_dimension": int(config61["model"]["embedding_dimension"]),
            "licence": "Fine-tuned from the OxWearables ssl-wearables HARNet5 checkpoint; distributed under the "
                       "University of Oxford Academic Use Licence (non-commercial). Copyright (c) 2022, University of Oxford.",
        },
        "mstcnpp": {
            "architecture": architecture,
            "temporal_radius_tokens": int(BehaviorMSTCNPP(**architecture).temporal_radius),
        },
        "folds": folds,
    }
    if include_raw:
        manifest["raw_mstcnpp"] = {
            "architecture": raw_architecture,
            "chunk_samples": int(config149["data"]["chunk_samples"]),
            "emission_samples": int(config149["data"]["emission_samples"]),
            "input": "unclipped 50-Hz X, Y, Z in g, z-scored per axis with the fold's training statistics "
                     "(axis_mean, axis_std in each file); edges padded by repeating the first/last sample",
        }
    if include_mono:
        summary = json.loads((mono_release / "release_summary.json").read_text(encoding="utf-8"))
        target = args.output / "monoselfpab.pt"
        payload = torch.load(mono_release / "monoselfpab.pt", map_location="cpu", weights_only=False)
        torch.save({"format": WEIGHTS_FORMAT, "model": "monoselfpab", "state_dict": clean_state(payload["state_dict"])},
                   target)
        manifest["monoselfpab"] = {
            "file": target.name, "sha256": sha256_file(target),
            "description": "MonoSelfPAB (HUNT4-pretrained encoder, fine-tuned) fitted on all children with the "
                           "paper's recipe, replaying the median locked epoch count of the five selection fits",
            "locked_epoch": int(summary["locked_epoch"]),
            "stft": {"n_fft": 50, "hop_length": 25, "win_length": 50, "window": "hann"},
            "context_tokens": 119, "stride_tokens": 60,
            "normalization": summary["stft_normalization"],
            "input": "unclipped 50-Hz X, Y, Z in g; one token every 0.5 s",
            "licence": "Fine-tuned from the SelfPAB MonoSelfPAB checkpoint (MIT licence, ntnu-ai-lab/SelfPAB).",
        }
        manifest["description"] += " The ensemble members MS-TCN++ on raw acceleration (one per fold) and MonoSelfPAB (one model) are included."
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.private_mapping:
        args.private_mapping.parent.mkdir(parents=True, exist_ok=True)
        with args.private_mapping.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["fold", "study_id"])
            writer.writeheader()
            writer.writerows(mapping)
    print(f"Wrote {len(folds)} folds to {args.output}")


if __name__ == "__main__":
    main()
