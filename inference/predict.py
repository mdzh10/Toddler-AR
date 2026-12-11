"""Apply the released HARNet5 + MS-TCN++ (or standalone HARNet5) models to a new
hip accelerometer recording.

The script reproduces the preprocessing used in the paper:

1. resample the triaxial acceleration (in g) to 50 Hz with the same
   anti-aliasing filter used to build the training timeline;
2. clip every axis to +/-3 g;
3. cut 5-s windows (250 samples) centred every 0.5 s (25 samples), keeping
   only centres at which the full window lies inside the recording;
4. HARNet5 (fine-tuned) turns each window into a 512-dimensional embedding,
   and MS-TCN++ labels the embedding sequence (or, with ``--model harnet5``,
   the HARNet5 classification head labels each window on its own).

The release contains one model pair per leave-one-subject-out fold.  By
default, the class probabilities from all fold models in the weights folder
are averaged; ``--folds`` selects a subset.  No smoothing or other
post-processing is applied to the predictions.

Example
-------
python inference/predict.py --input recording.csv --sampling-rate 100 \
    --weights weights --upstream third_party/ssl-wearables --output predictions/recording
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from toddler_ar.deep_models import BehaviorMSTCNPP  # noqa: E402
from toddler_ar.harnet import AdaptivePooledHaRNet, import_upstream_resnet  # noqa: E402
from toddler_ar.timeline import resample_continuous_timeline  # noqa: E402

WEIGHTS_FORMAT = "toddler-ar-weights-v1"
MODEL_HZ = 50
ACTIGRAPH_COLUMNS = ("Accelerometer X", "Accelerometer Y", "Accelerometer Z")


# ----------------------------------------------------------------------------- input
def read_acceleration(path: Path, columns: list[str] | None, skiprows: int | None) -> np.ndarray:
    """Return an (N, 3) float64 array of X, Y, Z acceleration in g."""

    if path.suffix.lower() == ".npy":
        values = np.load(path)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"{path} must hold an (N, 3) array, got {values.shape}")
        return np.asarray(values, dtype=np.float64)
    if skiprows is None:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            first_line = handle.readline()
        # ActiLife RAW .csv exports start with a 10-line file header.
        skiprows = 10 if "ActiGraph" in first_line else 0
    frame = pd.read_csv(path, skiprows=skiprows)
    if columns is None:
        lowered = {name.strip().lower(): name for name in frame.columns}
        for candidate in (ACTIGRAPH_COLUMNS, ("x", "y", "z"), ("acc_x", "acc_y", "acc_z")):
            found = [lowered.get(name.lower()) for name in candidate]
            if all(found):
                columns = found  # type: ignore[assignment]
                break
    if columns is None:
        raise ValueError(
            "Could not find the X, Y, Z columns. Name them with --columns, e.g. "
            '--columns "Accelerometer X" "Accelerometer Y" "Accelerometer Z"'
        )
    values = frame[list(columns)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("The acceleration contains missing or non-finite values")
    return values


def resample_to_model_rate(acceleration: np.ndarray, sampling_rate: float, clip_g: float) -> np.ndarray:
    """Resample with the training pipeline's filter, then clip to +/-clip_g."""

    if sampling_rate == MODEL_HZ:
        resampled = acceleration.astype(np.float32)
    else:
        dummy = np.zeros(len(acceleration), dtype=np.int64)
        lookup = np.zeros(1, dtype=np.int8)
        resampled = resample_continuous_timeline(
            acceleration, dummy, sampling_rate, MODEL_HZ, lookup, lookup
        ).accel
    resampled = np.ascontiguousarray(resampled, dtype=np.float32)
    np.clip(resampled, -clip_g, clip_g, out=resampled)
    return resampled


def prediction_centres(n_samples: int, window: int, hop: int) -> np.ndarray:
    """Centres on the 0.5-s grid whose full window lies inside the recording."""

    half = window // 2
    first = ((half + hop - 1) // hop) * hop
    last = n_samples - (window - half)
    if last < first:
        return np.empty(0, dtype=np.int64)
    return np.arange(first, last + 1, hop, dtype=np.int64)


# ----------------------------------------------------------------------------- weights
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(weights: Path) -> dict:
    manifest_path = weights / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; see weights/README.md")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"Unsupported weights format: {manifest.get('format')}")
    return manifest


def select_folds(manifest: dict, request: str | None) -> list[dict]:
    folds = manifest["folds"]
    if not request or request == "all":
        return folds
    wanted: set[int] = set()
    for part in request.split(","):
        if "-" in part:
            low, high = part.split("-")
            wanted.update(range(int(low), int(high) + 1))
        else:
            wanted.add(int(part))
    chosen = [fold for fold in folds if int(fold["index"]) in wanted]
    if not chosen:
        raise ValueError(f"No folds match --folds {request}")
    return chosen


def load_state(path: Path, expected_sha256: str | None, verify: bool) -> dict:
    if verify and expected_sha256 and sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Checksum mismatch for {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"{path} is not a {WEIGHTS_FORMAT} file")
    return payload


def build_harnet5(upstream: Path, manifest: dict, state: dict) -> torch.nn.Module:
    spec = manifest["harnet5"]
    resnet = import_upstream_resnet(upstream)
    model = AdaptivePooledHaRNet(
        resnet(
            output_size=int(spec["num_classes"]),
            n_channels=3,
            is_eva=True,
            resnet_version=1,
            epoch_len=int(spec["context_seconds"]),
        )
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


def build_mstcnpp(manifest: dict, state: dict) -> BehaviorMSTCNPP:
    model = BehaviorMSTCNPP(**manifest["mstcnpp"]["architecture"])
    model.load_state_dict(state, strict=True)
    return model.eval()


# ----------------------------------------------------------------------------- models
@torch.inference_mode()
def harnet_outputs(
    model: torch.nn.Module,
    acceleration: np.ndarray,
    starts: np.ndarray,
    window: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """512-d embeddings (rounded to float16, as cached in the paper) and head probabilities."""

    features, probabilities = [], []
    for offset in range(0, len(starts), batch_size):
        batch = starts[offset : offset + batch_size]
        x = np.stack([acceleration[s : s + window].T for s in batch]).astype(np.float32)
        x = torch.from_numpy(x).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pooled = model.temporal_pool(model.feature_extractor(x))
            logits = model.classifier(pooled.flatten(1))
        features.append(pooled[..., 0].float().cpu().numpy().astype(np.float16))
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(features).astype(np.float32), np.concatenate(probabilities)


@torch.inference_mode()
def mstcnpp_probabilities(model: BehaviorMSTCNPP, features: np.ndarray, device: torch.device) -> np.ndarray:
    values = torch.from_numpy(np.ascontiguousarray(features.T)).unsqueeze(0).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(values)[-1]
    return torch.softmax(logits.float(), dim=1)[0].T.cpu().numpy()


def chunks(total: int, size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, total, size):
        yield start, min(total, start + size)


def predict(
    acceleration_50hz: np.ndarray,
    centres: np.ndarray,
    folds: list[dict],
    manifest: dict,
    weights: Path,
    upstream: Path,
    model_name: str,
    device: torch.device,
    chunk_tokens: int,
    batch_size: int,
    verify: bool,
) -> np.ndarray:
    window = int(manifest["window_samples"])
    half = window // 2
    starts = centres - half
    n_classes = len(manifest["class_names"])
    total = np.zeros((len(centres), n_classes), dtype=np.float64)
    # MS-TCN++ output at a token depends on +/- temporal_radius neighbouring tokens.
    # Processing overlapping chunks with this margin gives the same result as one pass.
    margin = int(manifest["mstcnpp"]["temporal_radius_tokens"]) if model_name == "harnet5_mstcnpp" else 0
    for number, fold in enumerate(folds, start=1):
        print(f"[{number}/{len(folds)}] {fold['name']}", flush=True)
        harnet_payload = load_state(weights / fold["harnet5"]["file"], fold["harnet5"]["sha256"], verify)
        harnet = build_harnet5(upstream, manifest, harnet_payload["state_dict"]).to(device)
        temporal = None
        if model_name == "harnet5_mstcnpp":
            mstcn_payload = load_state(weights / fold["mstcnpp"]["file"], fold["mstcnpp"]["sha256"], verify)
            temporal = build_mstcnpp(manifest, mstcn_payload["state_dict"]).to(device)
        for begin, end in chunks(len(centres), chunk_tokens):
            low, high = max(0, begin - margin), min(len(centres), end + margin)
            features, head = harnet_outputs(harnet, acceleration_50hz, starts[low:high], window, batch_size, device)
            if temporal is None:
                probability = head
            else:
                probability = mstcnpp_probabilities(temporal, features, device)
            total[begin:end] += probability[begin - low : begin - low + (end - begin)]
        del harnet, temporal
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return total / len(folds)


# ----------------------------------------------------------------------------- main
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help=".csv or .npy file with X, Y, Z acceleration in g")
    parser.add_argument("--sampling-rate", type=float, required=True, help="sampling rate of the input in Hz")
    parser.add_argument("--output", type=Path, required=True, help="output prefix, e.g. predictions/child01")
    parser.add_argument("--weights", type=Path, default=REPOSITORY / "weights")
    parser.add_argument("--upstream", type=Path, default=REPOSITORY / "third_party" / "ssl-wearables",
                        help="ssl-wearables checkout (architecture code only)")
    parser.add_argument("--model", choices=("harnet5_mstcnpp", "harnet5"), default="harnet5_mstcnpp")
    parser.add_argument("--folds", default="all", help='fold models to average: "all" (default), "1", "1-5" or "1,4,9"')
    parser.add_argument("--columns", nargs=3, default=None, metavar=("X", "Y", "Z"), help="CSV column names")
    parser.add_argument("--skiprows", type=int, default=None, help="CSV header lines to skip (ActiLife files are detected)")
    parser.add_argument("--start-time", default=None, help="optional ISO time of the first sample, adds a timestamp column")
    parser.add_argument("--device", default="auto", help='"auto", "cpu" or "cuda"')
    parser.add_argument("--chunk-minutes", type=float, default=60.0, help="length of each processing chunk")
    parser.add_argument("--batch-size", type=int, default=256, help="HARNet5 windows per batch")
    parser.add_argument("--skip-checksums", action="store_true", help="do not verify weight checksums")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    manifest = load_manifest(args.weights)
    folds = select_folds(manifest, args.folds)
    names = list(manifest["class_names"])
    window, hop = int(manifest["window_samples"]), int(manifest["hop_samples"])

    raw = read_acceleration(args.input, args.columns, args.skiprows)
    acceleration = resample_to_model_rate(raw, args.sampling_rate, float(manifest["clip_g"]))
    centres = prediction_centres(len(acceleration), window, hop)
    if not len(centres):
        raise ValueError("The recording is shorter than one 5-s window")
    print(f"{len(raw)} samples at {args.sampling_rate:g} Hz -> {len(centres)} predictions every "
          f"{hop / MODEL_HZ:g} s; model {args.model}; {len(folds)} fold model(s); device {device}", flush=True)

    chunk_tokens = max(1, int(round(args.chunk_minutes * 60 * MODEL_HZ / hop)))
    probability = predict(acceleration, centres, folds, manifest, args.weights, args.upstream, args.model,
                          device, chunk_tokens, args.batch_size, not args.skip_checksums)

    frame = pd.DataFrame({"time_seconds": centres / MODEL_HZ})
    if args.start_time:
        frame.insert(0, "timestamp", pd.Timestamp(args.start_time) + pd.to_timedelta(frame["time_seconds"], unit="s"))
    for index, name in enumerate(names):
        frame[f"prob_{name}"] = probability[:, index]
    frame["predicted"] = [names[i] for i in probability.argmax(axis=1)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output.with_name(args.output.name + "_predictions.csv"), index=False)
    step_minutes = hop / MODEL_HZ / 60.0
    counts = frame["predicted"].value_counts()
    summary = {
        "input": args.input.name,
        "model": args.model,
        "fold_models": [fold["name"] for fold in folds],
        "predictions": int(len(frame)),
        "minutes_covered": float(len(frame) * step_minutes),
        "minutes": {name: float(counts.get(name, 0) * step_minutes) for name in names},
    }
    summary["percent"] = {name: 100.0 * summary["minutes"][name] / summary["minutes_covered"] for name in names}
    args.output.with_name(args.output.name + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["minutes"], indent=2))


if __name__ == "__main__":
    main()
