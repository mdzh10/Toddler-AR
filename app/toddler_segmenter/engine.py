"""Apply the trained models to a recording.

Each continuous stretch of data is resampled to 50 Hz with the training pipeline's anti-aliasing
filter and clipped at +/-3 g (``inference/predict.py``), then predicted every 0.5 s from 5-s windows.
The models are those of ``inference/predict.py``:

* ``harnet5_mstcnpp`` - HARNet5 + MS-TCN++, the paper's model: fine-tuned HARNet5 embeddings
  labelled in sequence by MS-TCN++;
* ``harnet5`` - the HARNet5 window classifier alone (same forward pass).

Each model has one network per leave-one-subject-out fold; the selected folds are averaged.
No smoothing or other post-processing is applied.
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


# ----------------------------------------------------------------------------- weights
def model_keys() -> list[str]:
    """Model keys of model_config.json, recommended first."""
    config = model_config()
    return sorted(config["models"], key=lambda k: k != config["default"])


class ModelBank:
    """Loads the models once and keeps them in memory."""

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
        self._fold_models: dict[str, tuple[torch.nn.Module, torch.nn.Module]] = {}

    def folds(self, count: int | None) -> list[dict]:
        """All folds, or `count` folds spread evenly over the 48."""
        folds = self.manifest["folds"]
        if not count or count >= len(folds):
            return folds
        picks = np.unique(np.linspace(0, len(folds) - 1, count).round().astype(int))
        return [folds[i] for i in picks]

    def _state(self, entry: dict) -> dict:
        return predict_module.load_state(self.weights / entry["file"], entry["sha256"], self.verify)

    def harnet_pair(self, fold: dict):
        name = fold["name"]
        if name not in self._fold_models:
            p = predict_module
            harnet = p.build_harnet5(self.upstream, self.manifest, self._state(fold["harnet5"])["state_dict"])
            temporal = p.build_mstcnpp(self.manifest, self._state(fold["mstcnpp"])["state_dict"])
            self._fold_models[name] = (harnet.to(self.device), temporal.to(self.device))
        return self._fold_models[name]


# ----------------------------------------------------------------------------- segmentation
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


def fold_average_probabilities(bank: ModelBank, model_key: str, acceleration: np.ndarray, centres: np.ndarray,
                               folds: list[dict], batch_size: int = 256, chunk_minutes: float = 60.0,
                               progress: Progress | None = None, done: float = 0.0, step: float = 1.0) -> np.ndarray:
    """Group probabilities for one stretch of clipped 50-Hz acceleration, averaged over the folds."""
    p = predict_module
    manifest = bank.manifest
    window = int(manifest["window_samples"])
    starts = centres - window // 2
    margin = int(manifest["mstcnpp"]["temporal_radius_tokens"])
    chunk = max(1, int(round(chunk_minutes * 60 * MODEL_HZ / int(manifest["hop_samples"]))))
    out = np.zeros((len(centres), len(GROUPS)))
    for number, fold in enumerate(folds, start=1):
        harnet, temporal = bank.harnet_pair(fold)
        for begin, end in p.chunks(len(centres), chunk):
            low, high = max(0, begin - margin), min(len(centres), end + margin)
            features, head = p.harnet_outputs(harnet, acceleration, starts[low:high], window, batch_size, bank.device)
            keep = slice(begin - low, begin - low + (end - begin))
            if model_key == "harnet5":
                out[begin:end] += head[keep]
            else:
                out[begin:end] += p.mstcnpp_probabilities(temporal, features, bank.device)[keep]
        if progress:
            progress(done + step * number / len(folds), f"model {number} of {len(folds)}")
    return out / len(folds)


def segment(recording: Recording, bank: ModelBank, model_key: str | None = None, fold_count: int | None = None,
            progress: Progress | None = None, batch_size: int = 256, chunk_minutes: float = 60.0) -> Segmentation:
    config = model_config()
    model_key = model_key or config["default"]
    if model_key not in config["models"]:
        raise ValueError(f"Unknown model '{model_key}'; choose one of {sorted(config['models'])}.")
    p = predict_module
    manifest = bank.manifest
    window, hop = int(manifest["window_samples"]), int(manifest["hop_samples"])
    min_samples = int(np.ceil((window + 1) * recording.sampling_rate / MODEL_HZ))
    stretches = continuous_stretches(recording.valid, min_samples)
    prepared = []
    for start, end in stretches:
        acceleration = p.resample_to_model_rate(recording.xyz[start:end], recording.sampling_rate,
                                                float(manifest["clip_g"]))
        centres = p.prediction_centres(len(acceleration), window, hop)
        if len(centres):
            prepared.append((start / recording.sampling_rate, acceleration, centres))
    if not prepared:
        raise ValueError("No continuous stretch of data is long enough to classify (at least 5 s are needed).")

    folds = bank.folds(fold_count)
    rows = []
    for number, (offset, acceleration, centres) in enumerate(prepared):
        probabilities = fold_average_probabilities(bank, model_key, acceleration, centres, folds, batch_size,
                                                   chunk_minutes, progress, number / len(prepared), 1 / len(prepared))
        frame = pd.DataFrame(probabilities, columns=[f"prob_{g}" for g in GROUPS])
        frame.insert(0, "time_s", offset + centres / MODEL_HZ)
        rows.append(frame)
    if progress:
        progress(1.0, "Done")
    predictions = pd.concat(rows, ignore_index=True)
    probabilities = predictions[[f"prob_{g}" for g in GROUPS]].to_numpy()
    predictions["group"] = np.asarray(GROUPS)[probabilities.argmax(1)]
    predictions["certainty"] = probabilities.max(1)
    return Segmentation(predictions, model_key, config["models"][model_key]["label"], len(folds), str(bank.device),
                        [(a / recording.sampling_rate, b / recording.sampling_rate) for a, b in stretches])
