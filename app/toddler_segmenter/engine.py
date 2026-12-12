"""Apply the trained models to a recording.

The preprocessing and model code are those of ``inference/predict.py`` (and therefore of the
paper): resampling to 50 Hz with the training pipeline's anti-aliasing filter, clipping at
+/-3 g, 5-s windows centred every 0.5 s, fine-tuned HARNet5 embeddings and MS-TCN++, and no
smoothing or other post-processing. Each continuous stretch of data is segmented on its own.

The released weights hold one model pair (HARNet5 and MS-TCN++) per leave-one-subject-out
fold. The probabilities of the selected fold models are averaged.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .groups import GROUPS
from .readers import Recording

APP = Path(__file__).resolve().parents[1]
REPOSITORY = APP.parent
DEFAULT_WEIGHTS = REPOSITORY / "weights"
DEFAULT_UPSTREAM = REPOSITORY / "third_party" / "ssl-wearables"
MODEL_HZ = 50

Progress = Callable[[float, str], None]


def _load_predict_module():
    """Import inference/predict.py, which holds the paper's preprocessing and model code."""
    sys.path.insert(0, str(REPOSITORY / "src"))
    spec = importlib.util.spec_from_file_location("toddler_ar_predict", REPOSITORY / "inference" / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


predict_module = _load_predict_module()


def model_config() -> dict:
    return json.loads((APP / "model_config.json").read_text(encoding="utf-8"))


def choose_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class ModelBank:
    """Loads the fold models once and keeps them in memory."""

    def __init__(self, weights: Path = DEFAULT_WEIGHTS, upstream: Path = DEFAULT_UPSTREAM,
                 device: str = "auto", verify_checksums: bool = True):
        self.weights = Path(weights)
        self.upstream = Path(upstream)
        self.device = choose_device(device)
        self.verify = verify_checksums
        self.manifest = predict_module.load_manifest(self.weights)
        if list(self.manifest["class_names"]) != GROUPS:
            raise ValueError(f"Unexpected classes in the weights: {self.manifest['class_names']}")
        if not (self.upstream / "sslearning").exists():
            raise FileNotFoundError(
                f"HARNet5 architecture code not found in {self.upstream}. Clone OxWearables/ssl-wearables "
                "there (see app/README.md)."
            )
        self._models: dict[str, tuple[torch.nn.Module, torch.nn.Module]] = {}

    @property
    def fold_names(self) -> list[str]:
        return [fold["name"] for fold in self.manifest["folds"]]

    def folds(self, count: int | None) -> list[dict]:
        """All folds, or `count` folds spread evenly over the 48."""
        folds = self.manifest["folds"]
        if not count or count >= len(folds):
            return folds
        picks = np.unique(np.linspace(0, len(folds) - 1, count).round().astype(int))
        return [folds[i] for i in picks]

    def load(self, fold: dict) -> tuple[torch.nn.Module, torch.nn.Module]:
        if fold["name"] not in self._models:
            p = predict_module
            harnet_state = p.load_state(self.weights / fold["harnet5"]["file"], fold["harnet5"]["sha256"], self.verify)
            temporal_state = p.load_state(self.weights / fold["mstcnpp"]["file"], fold["mstcnpp"]["sha256"], self.verify)
            harnet = p.build_harnet5(self.upstream, self.manifest, harnet_state["state_dict"]).to(self.device)
            temporal = p.build_mstcnpp(self.manifest, temporal_state["state_dict"]).to(self.device)
            self._models[fold["name"]] = (harnet, temporal)
        return self._models[fold["name"]]


@dataclass
class Segmentation:
    """Predictions every 0.5 s, with the time (s) from the start of the recording."""

    predictions: pd.DataFrame
    model_key: str
    model_label: str
    fold_count: int
    device: str
    stretches: list[tuple[float, float]] = field(default_factory=list)


def continuous_stretches(valid: np.ndarray, min_samples: int) -> list[tuple[int, int]]:
    """[start, end) sample ranges of consecutive valid samples, at least min_samples long."""
    padded = np.r_[False, valid, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_samples]


def segment(recording: Recording, bank: ModelBank, model_key: str | None = None, fold_count: int | None = None,
            progress: Progress | None = None, batch_size: int = 256, chunk_minutes: float = 60.0) -> Segmentation:
    config = model_config()
    model_key = model_key or config["default"]
    model = config["models"][model_key]
    members = {name: float(w) for name, w in model["members"].items()}
    unknown = set(members) - {"harnet5_mstcnpp", "harnet5"}
    if unknown:
        raise ValueError(f"Model members not available in this release: {sorted(unknown)}")
    p = predict_module
    manifest = bank.manifest
    window, hop = int(manifest["window_samples"]), int(manifest["hop_samples"])
    margin = int(manifest["mstcnpp"]["temporal_radius_tokens"])
    chunk = max(1, int(round(chunk_minutes * 60 * MODEL_HZ / hop)))
    min_samples = int(np.ceil((window + 1) * recording.sampling_rate / MODEL_HZ))
    stretches = continuous_stretches(recording.valid, min_samples)

    prepared = []  # (stretch start in seconds, 50-Hz acceleration, centres)
    for start, end in stretches:
        acceleration = p.resample_to_model_rate(recording.xyz[start:end], recording.sampling_rate,
                                                float(manifest["clip_g"]))
        centres = p.prediction_centres(len(acceleration), window, hop)
        if len(centres):
            prepared.append((start / recording.sampling_rate, acceleration, centres))
    if not prepared:
        raise ValueError("No continuous stretch of data is long enough to classify (at least 5 s are needed).")

    folds = bank.folds(fold_count)
    totals = [np.zeros((len(c), len(GROUPS))) for _, _, c in prepared]
    for number, fold in enumerate(folds):
        if progress:
            progress(number / len(folds), f"Model {number + 1} of {len(folds)}")
        harnet, temporal = bank.load(fold)
        for total, (_, acceleration, centres) in zip(totals, prepared):
            starts = centres - window // 2
            for begin, end in p.chunks(len(centres), chunk):
                low, high = max(0, begin - margin), min(len(centres), end + margin)
                features, head = p.harnet_outputs(harnet, acceleration, starts[low:high], window, batch_size,
                                                  bank.device)
                combined = np.zeros_like(head, dtype=np.float64)
                if "harnet5" in members:
                    combined += members["harnet5"] * head
                if "harnet5_mstcnpp" in members:
                    combined += members["harnet5_mstcnpp"] * p.mstcnpp_probabilities(temporal, features, bank.device)
                total[begin:end] += combined[begin - low: begin - low + (end - begin)]
    if progress:
        progress(1.0, "Done")

    weight = sum(members.values()) * len(folds)
    rows = []
    for (offset, _, centres), total in zip(prepared, totals):
        frame = pd.DataFrame(total / weight, columns=[f"prob_{g}" for g in GROUPS])
        frame.insert(0, "time_s", offset + centres / MODEL_HZ)
        rows.append(frame)
    predictions = pd.concat(rows, ignore_index=True)
    probabilities = predictions[[f"prob_{g}" for g in GROUPS]].to_numpy()
    predictions["group"] = np.asarray(GROUPS)[probabilities.argmax(1)]
    predictions["certainty"] = probabilities.max(1)
    return Segmentation(predictions, model_key, model["label"], len(folds), str(bank.device),
                        [(a / recording.sampling_rate, b / recording.sampling_rate) for a, b in stretches])
