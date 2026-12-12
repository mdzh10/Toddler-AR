"""Apply the trained models to a recording.

Each continuous stretch of data is resampled to 50 Hz with the training pipeline's anti-aliasing
filter (``inference/predict.py``) and predicted every 0.5 s. The available models (members) are:

* ``harnet5_mstcnpp`` - HARNet5 + MS-TCN++, the paper's model: input clipped at +/-3 g, 5-s windows,
  fine-tuned HARNet5 embeddings and MS-TCN++ (code and weights of ``inference/predict.py``);
* ``harnet5`` - the HARNet5 window classifier alone (same forward pass);
* ``raw_mstcnpp`` - MS-TCN++ on raw acceleration (script 149): unclipped 50-Hz signal, z-scored
  with each fold's training statistics, 8,192-sample chunks of which the central 4,096 are kept;
* ``monoselfpab`` - MonoSelfPAB (scripts 37, 55 and 63): STFT tokens every 0.5 s, HUNT4-pretrained
  transformer encoder fine-tuned on the study, 119-token chunks every 60 tokens, averaged.

Fold-based members (one model per leave-one-subject-out fold) are averaged over the selected
folds. Members are then combined by the arithmetic or geometric mean given in model_config.json.
No smoothing or other post-processing is applied.
"""

from __future__ import annotations

import importlib.util
import json
import math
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
FOLD_MEMBERS = ("harnet5_mstcnpp", "harnet5", "raw_mstcnpp")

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


# ----------------------------------------------------------------------------- members
@torch.inference_mode()
def raw_mstcnpp_probabilities(model: torch.nn.Module, acceleration: np.ndarray, centres: np.ndarray,
                              mean: np.ndarray, std: np.ndarray, chunk: int, emission: int,
                              device: torch.device, batch_size: int = 8) -> np.ndarray:
    """Script 149's inference: z-scored chunks, edges padded by repeating the end samples."""
    n = len(acceleration)
    margin = (chunk - emission) // 2
    x = np.asarray(acceleration, dtype=np.float32)
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    out = np.full((len(centres), len(GROUPS)), np.nan, dtype=np.float32)
    starts = list(range(0, n, emission))
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset: offset + batch_size]
        chunks = [torch.from_numpy(((x[np.clip(np.arange(s - margin, s - margin + chunk), 0, n - 1)] - mean) / std).T.copy())
                  for s in batch_starts]
        values = torch.stack(chunks).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(values)[-1]
        probability = torch.softmax(logits.float(), 1).permute(0, 2, 1).cpu().numpy()
        for row, s in enumerate(batch_starts):
            mask = (centres >= s) & (centres < s + emission)
            out[mask] = probability[row, centres[mask] - s + margin]
    return out


def official_stft(raw_xyz: np.ndarray) -> np.ndarray:
    """SelfPAB's STFT tokens (script 37): 1-s Hann windows every 0.5 s, 3 axes x 26 bins."""
    values = torch.from_numpy(np.ascontiguousarray(raw_xyz, dtype=np.float32))
    spectrum = torch.stft(values.T.contiguous(), n_fft=50, hop_length=25, win_length=50,
                          window=torch.hann_window(50), center=False, return_complex=True).abs()
    return spectrum.permute(2, 0, 1).reshape(spectrum.shape[-1], 78).numpy()


def mono_chunk_starts(length: int, context: int, stride: int) -> list[int]:
    if length <= context:
        return [0]
    starts = list(range(0, length - context + 1, stride))
    if starts[-1] != length - context:
        starts.append(length - context)
    return starts


@torch.inference_mode()
def monoselfpab_probabilities(model: torch.nn.Module, acceleration: np.ndarray, centres: np.ndarray, spec: dict,
                              device: torch.device, batch_size: int = 32) -> np.ndarray:
    """Scripts 37/55's inference: one STFT token per 0.5 s, overlapping chunks averaged."""
    n = len(acceleration)
    first, last = 25, int(math.floor((n - 25) / 25) * 25)
    tokens = np.arange(first, last + 1, 25)
    raw = np.asarray(acceleration[tokens[0] - 25: tokens[-1] + 25], dtype=np.float32)
    mean = np.asarray(spec["normalization"]["mean"], np.float32)
    std = np.asarray(spec["normalization"]["std"], np.float32)
    features = ((official_stft(raw) - mean) / std).astype(np.float32)
    assert len(features) == len(tokens)
    context, stride = int(spec["context_tokens"]), int(spec["stride_tokens"])
    total = np.zeros((len(tokens), len(GROUPS)), np.float64)
    count = np.zeros(len(tokens), np.int32)
    starts = mono_chunk_starts(len(tokens), context, stride)
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset: offset + batch_size]
        x = np.zeros((len(batch_starts), context, 78), np.float32)
        valid = np.zeros((len(batch_starts), context), bool)
        lengths = []
        for row, s in enumerate(batch_starts):
            length = min(context, len(tokens) - s)
            x[row, :length] = features[s: s + length]
            valid[row, :length] = True
            lengths.append(length)
        xt, vt = torch.from_numpy(x).to(device), torch.from_numpy(valid).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model.head(model.encoder(xt, key_padding_mask=~vt))
        probability = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for row, (s, length) in enumerate(zip(batch_starts, lengths)):
            total[s: s + length] += probability[row, :length]
            count[s: s + length] += 1
    total /= count[:, None]
    return total[(centres - first) // 25]


# ----------------------------------------------------------------------------- weights
def members_in_manifest(manifest: dict) -> set[str]:
    members = {"harnet5_mstcnpp", "harnet5"}
    if "raw_mstcnpp" in manifest and all("raw_mstcnpp" in f for f in manifest["folds"]):
        members.add("raw_mstcnpp")
    if "monoselfpab" in manifest:
        members.add("monoselfpab")
    return members


def models_for(members: set[str]) -> list[str]:
    """Model keys of model_config.json that the available members can run, recommended first."""
    config = model_config()
    keys = [k for k, m in config["models"].items() if set(m["members"]) <= members]
    return sorted(keys, key=lambda k: k != config["default"])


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
        self._fold_models: dict[tuple[str, str], object] = {}
        self._mono: torch.nn.Module | None = None

    @property
    def available_members(self) -> set[str]:
        return members_in_manifest(self.manifest)

    def available_models(self) -> list[str]:
        return models_for(self.available_members)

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
        key = (fold["name"], "harnet")
        if key not in self._fold_models:
            p = predict_module
            harnet = p.build_harnet5(self.upstream, self.manifest, self._state(fold["harnet5"])["state_dict"])
            temporal = p.build_mstcnpp(self.manifest, self._state(fold["mstcnpp"])["state_dict"])
            self._fold_models[key] = (harnet.to(self.device), temporal.to(self.device))
        return self._fold_models[key]

    def raw_model(self, fold: dict):
        key = (fold["name"], "raw")
        if key not in self._fold_models:
            from toddler_ar.deep_models import BehaviorMSTCNPP
            payload = self._state(fold["raw_mstcnpp"])
            model = BehaviorMSTCNPP(**self.manifest["raw_mstcnpp"]["architecture"])
            model.load_state_dict(payload["state_dict"], strict=True)
            self._fold_models[key] = (model.eval().to(self.device), np.asarray(payload["axis_mean"], np.float32),
                                      np.asarray(payload["axis_std"], np.float32))
        return self._fold_models[key]

    def monoselfpab(self) -> torch.nn.Module:
        if self._mono is None:
            from toddler_ar.monoselfpab import MonoSelfPABEncoder, MonoSelfPABToddlerClassifier
            spec = self.manifest["monoselfpab"]
            payload = self._state(spec)
            model = MonoSelfPABToddlerClassifier(MonoSelfPABEncoder(), classes=len(GROUPS))
            model.load_state_dict(payload["state_dict"], strict=True)
            self._mono = model.eval().to(self.device)
        return self._mono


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
    members: dict[str, float] = field(default_factory=dict)


def continuous_stretches(valid: np.ndarray, min_samples: int) -> list[tuple[int, int]]:
    """[start, end) sample ranges of consecutive valid samples, at least min_samples long."""
    padded = np.r_[False, valid, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_samples]


def combine(member_probabilities: dict[str, np.ndarray], weights: dict[str, float], combiner: str) -> np.ndarray:
    total = sum(weights.values())
    if combiner == "geometric":
        log = sum(w * np.log(np.clip(member_probabilities[m], 1e-9, 1.0)) for m, w in weights.items()) / total
        log -= log.max(1, keepdims=True)
        out = np.exp(log)
        return out / out.sum(1, keepdims=True)
    return sum(w * member_probabilities[m] for m, w in weights.items()) / total


def member_probabilities(bank: ModelBank, members: set[str], acceleration: np.ndarray, centres: np.ndarray,
                         folds: list[dict], batch_size: int = 256, chunk_minutes: float = 60.0,
                         progress: Progress | None = None, done: float = 0.0, step: float = 1.0) -> dict[str, np.ndarray]:
    """Probabilities of each member for one stretch of unclipped 50-Hz acceleration (fold models averaged)."""
    p = predict_module
    manifest = bank.manifest
    window = int(manifest["window_samples"])
    clipped = np.clip(acceleration, -float(manifest["clip_g"]), float(manifest["clip_g"])).astype(np.float32)
    starts = centres - window // 2
    margin = int(manifest["mstcnpp"]["temporal_radius_tokens"])
    chunk = max(1, int(round(chunk_minutes * 60 * MODEL_HZ / int(manifest["hop_samples"]))))
    out = {m: np.zeros((len(centres), len(GROUPS))) for m in members}
    fold_members = members & set(FOLD_MEMBERS)
    units = len(folds) * (bool(fold_members & {"harnet5", "harnet5_mstcnpp"}) + ("raw_mstcnpp" in members)) + \
        ("monoselfpab" in members)
    finished = 0

    def tick(message):
        nonlocal finished
        finished += 1
        if progress:
            progress(done + step * finished / max(units, 1), message)

    for number, fold in enumerate(folds, start=1):
        if fold_members & {"harnet5", "harnet5_mstcnpp"}:
            harnet, temporal = bank.harnet_pair(fold)
            for begin, end in p.chunks(len(centres), chunk):
                low, high = max(0, begin - margin), min(len(centres), end + margin)
                features, head = p.harnet_outputs(harnet, clipped, starts[low:high], window, batch_size, bank.device)
                keep = slice(begin - low, begin - low + (end - begin))
                if "harnet5" in members:
                    out["harnet5"][begin:end] += head[keep]
                if "harnet5_mstcnpp" in members:
                    out["harnet5_mstcnpp"][begin:end] += p.mstcnpp_probabilities(temporal, features, bank.device)[keep]
            tick(f"HARNet5 + MS-TCN++, model {number} of {len(folds)}")
        if "raw_mstcnpp" in members:
            model, mean, std = bank.raw_model(fold)
            spec = manifest["raw_mstcnpp"]
            out["raw_mstcnpp"] += raw_mstcnpp_probabilities(model, acceleration, centres, mean, std,
                                                            int(spec["chunk_samples"]), int(spec["emission_samples"]),
                                                            bank.device)
            tick(f"MS-TCN++ on raw acceleration, model {number} of {len(folds)}")
    for m in fold_members:
        out[m] /= len(folds)
    if "monoselfpab" in members:
        out["monoselfpab"] = monoselfpab_probabilities(bank.monoselfpab(), acceleration, centres,
                                                       manifest["monoselfpab"], bank.device)
        tick("MonoSelfPAB")
    return out


def segment(recording: Recording, bank: ModelBank, model_key: str | None = None, fold_count: int | None = None,
            progress: Progress | None = None, batch_size: int = 256, chunk_minutes: float = 60.0) -> Segmentation:
    config = model_config()
    model_key = model_key or config["default"]
    model = config["models"][model_key]
    weights = {name: float(w) for name, w in model["members"].items()}
    missing = set(weights) - bank.available_members
    if missing:
        raise ValueError(f"The weights folder lacks the models needed for '{model['label']}': {sorted(missing)}")
    p = predict_module
    manifest = bank.manifest
    window, hop = int(manifest["window_samples"]), int(manifest["hop_samples"])
    min_samples = int(np.ceil((window + 1) * recording.sampling_rate / MODEL_HZ))
    stretches = continuous_stretches(recording.valid, min_samples)
    prepared = []
    for start, end in stretches:
        # Unclipped 50-Hz signal (raw MS-TCN++ and MonoSelfPAB); HARNet5 clips it at +/-3 g itself.
        acceleration = p.resample_to_model_rate(recording.xyz[start:end], recording.sampling_rate, float("inf"))
        centres = p.prediction_centres(len(acceleration), window, hop)
        if len(centres):
            prepared.append((start / recording.sampling_rate, acceleration, centres))
    if not prepared:
        raise ValueError("No continuous stretch of data is long enough to classify (at least 5 s are needed).")

    folds = bank.folds(fold_count)
    rows = []
    for number, (offset, acceleration, centres) in enumerate(prepared):
        probabilities = member_probabilities(bank, set(weights), acceleration, centres, folds, batch_size,
                                             chunk_minutes, progress, number / len(prepared), 1 / len(prepared))
        combined = combine(probabilities, weights, model.get("combiner", "mean"))
        frame = pd.DataFrame(combined, columns=[f"prob_{g}" for g in GROUPS])
        frame.insert(0, "time_s", offset + centres / MODEL_HZ)
        rows.append(frame)
    if progress:
        progress(1.0, "Done")
    predictions = pd.concat(rows, ignore_index=True)
    probabilities = predictions[[f"prob_{g}" for g in GROUPS]].to_numpy()
    predictions["group"] = np.asarray(GROUPS)[probabilities.argmax(1)]
    predictions["certainty"] = probabilities.max(1)
    return Segmentation(predictions, model_key, model["label"], len(folds), str(bank.device),
                        [(a / recording.sampling_rate, b / recording.sampling_rate) for a, b in stretches], weights)
