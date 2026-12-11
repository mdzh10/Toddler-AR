"""Pinned OxWearables HaRNet transfer utilities.

The upstream architecture and self-supervised checkpoint are intentionally
loaded from an explicitly configured, checksummed local snapshot.  Only the
feature extractor is pretrained; the downstream classifier is always newly
initialised for the five toddler behaviour classes.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import Dataset

from toddler_ar.deep_data import SubjectTimeline


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ResampledHaRNetTimeline:
    subject_id: str
    acceleration: np.ndarray
    behaviour: np.ndarray
    transient: np.ndarray
    valid: np.ndarray


def resample_timeline_for_harnet(
    timeline: SubjectTimeline,
    source_hz: int = 50,
    target_hz: int = 30,
    clip_g: float = 3.0,
) -> ResampledHaRNetTimeline:
    """Anti-alias resample XYZ and align categorical targets by timestamp."""

    if source_hz < 1 or target_hz < 1 or clip_g <= 0:
        raise ValueError("Sampling rates and clip bound must be positive")
    if timeline.acceleration.ndim != 2 or timeline.acceleration.shape[1] != 3:
        raise ValueError("HaRNet requires triaxial acceleration")
    if source_hz == target_hz:
        acceleration = timeline.acceleration.astype(np.float32, copy=True)
    else:
        divisor = int(np.gcd(source_hz, target_hz))
        acceleration = resample_poly(
            timeline.acceleration,
            up=target_hz // divisor,
            down=source_hz // divisor,
            axis=0,
            padtype="line",
        ).astype(np.float32, copy=False)
    np.clip(acceleration, -clip_g, clip_g, out=acceleration)
    # scipy.signal.resample_poly aligns output sample zero with input sample
    # zero. Nearest timestamp is appropriate for categorical annotations.
    source_indices = np.rint(
        np.arange(acceleration.shape[0], dtype=np.float64)
        * source_hz
        / target_hz
    ).astype(np.int64)
    source_indices = np.minimum(source_indices, timeline.behaviour.size - 1)
    return ResampledHaRNetTimeline(
        subject_id=timeline.subject_id,
        acceleration=np.ascontiguousarray(acceleration),
        behaviour=timeline.behaviour[source_indices].copy(),
        transient=timeline.transient[source_indices].copy(),
        valid=timeline.valid[source_indices].copy(),
    )


class HaRNetWindowDataset(Dataset):
    """Fixed-duration HaRNet windows with center labels and 50% overlap."""

    def __init__(
        self,
        timelines: dict[str, ResampledHaRNetTimeline],
        sampling_hz: int = 30,
        context_seconds: int = 10,
        num_classes: int = 5,
        overlap_fraction: float = 0.5,
        hop_samples: int | None = None,
        common_edge_half_samples: int | None = None,
    ) -> None:
        if context_seconds not in {5, 10} or sampling_hz not in {30, 50}:
            raise ValueError(
                "Controlled HaRNet inputs must be 5 or 10 seconds at 30 or 50 Hz"
            )
        if overlap_fraction != 0.5:
            raise ValueError("Training overlap is frozen at 50%")
        self.timelines = timelines
        self.num_classes = int(num_classes)
        self.length = sampling_hz * context_seconds
        self.hop = (
            int(round(self.length * (1.0 - overlap_fraction)))
            if hop_samples is None
            else int(hop_samples)
        )
        if self.hop < 1:
            raise ValueError("HaRNet window hop must be positive")
        self.index: list[tuple[str, int]] = []
        self.targets: list[int] = []
        for subject, timeline in sorted(timelines.items()):
            if common_edge_half_samples is None:
                starts = range(
                    0, timeline.behaviour.size - self.length + 1, self.hop
                )
            else:
                common_half = int(common_edge_half_samples)
                if common_half < self.length // 2:
                    raise ValueError("Common edge support is shorter than HaRNet context")
                centres = range(
                    common_half,
                    timeline.behaviour.size - common_half,
                    self.hop,
                )
                starts = (centre - self.length // 2 for centre in centres)
            for start in starts:
                centre = start + self.length // 2
                if timeline.valid[centre]:
                    target = int(timeline.behaviour[centre])
                    if not 0 <= target < self.num_classes:
                        raise ValueError("Invalid centre behaviour label")
                    self.index.append((subject, start))
                    self.targets.append(target)
        if not self.index:
            raise ValueError("No eligible HaRNet windows were generated")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        subject, start = self.index[index]
        timeline = self.timelines[subject]
        values = timeline.acceleration[start : start + self.length].T.copy()
        return (
            torch.from_numpy(values),
            torch.tensor(self.targets[index], dtype=torch.long),
        )


def _checkpoint_feature_state(checkpoint: Path) -> dict[str, torch.Tensor]:
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(stored, dict):
        raise TypeError("Pinned HaRNet checkpoint is not a state dictionary")
    output: dict[str, torch.Tensor] = {}
    for name, value in stored.items():
        normalized = name.removeprefix("module.")
        if normalized.startswith("feature_extractor."):
            output[normalized.removeprefix("feature_extractor.")] = value
    if not output:
        raise RuntimeError("No feature-extractor weights found in HaRNet checkpoint")
    return output


def import_upstream_resnet(upstream_root: Path) -> type[nn.Module]:
    upstream_root = upstream_root.resolve()
    if not (upstream_root / "sslearning" / "models" / "accNet.py").exists():
        raise FileNotFoundError("Pinned HaRNet architecture source is missing")
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    from sslearning.models.accNet import Resnet

    return Resnet


class AdaptivePooledHaRNet(nn.Module):
    """HaRNet with parameter-free temporal pooling before its native head.

    The native 30-Hz models produce one final temporal feature. Their matched
    50-Hz windows produce two. Adaptive average pooling restores the native
    classifier interface without adding learned parameters. At 30 Hz the
    wrapper is numerically an identity.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.feature_extractor = model.feature_extractor
        self.classifier = model.classifier
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, acceleration: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(acceleration)
        pooled = self.temporal_pool(features)
        return self.classifier(pooled.flatten(1))


def build_harnet(
    *,
    arm: str,
    upstream_root: Path,
    checkpoint: Path,
    expected_checkpoint_sha256: str,
    context_seconds: int,
    num_classes: int = 5,
    adaptive_temporal_pool: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a controlled scratch, frozen, or fine-tuned HaRNet arm."""

    if arm not in {"scratch", "pretrained_frozen", "pretrained_finetune"}:
        raise ValueError(f"Unknown HaRNet arm: {arm}")
    if context_seconds not in {5, 10}:
        raise ValueError("HaRNet context must be 5 or 10 seconds")
    actual_sha256 = sha256_file(checkpoint)
    if actual_sha256 != expected_checkpoint_sha256:
        raise RuntimeError("HaRNet checkpoint SHA-256 does not match the pin")
    resnet = import_upstream_resnet(upstream_root)
    model = resnet(
        output_size=int(num_classes),
        n_channels=3,
        is_eva=True,
        resnet_version=1,
        epoch_len=context_seconds,
    )
    loaded_tensors = 0
    if arm.startswith("pretrained"):
        supplied = _checkpoint_feature_state(checkpoint)
        expected = model.feature_extractor.state_dict()
        missing = sorted(set(expected).difference(supplied))
        mismatched = sorted(
            name
            for name in expected.keys() & supplied.keys()
            if expected[name].shape != supplied[name].shape
        )
        if missing or mismatched:
            raise RuntimeError(
                f"Incomplete HaRNet feature checkpoint: missing={missing}; "
                f"shape_mismatch={mismatched}"
            )
        model.feature_extractor.load_state_dict(
            {name: supplied[name] for name in expected}, strict=True
        )
        loaded_tensors = len(expected)
    if arm == "pretrained_frozen":
        model.feature_extractor.requires_grad_(False)
        model.feature_extractor.eval()
    if adaptive_temporal_pool:
        model = AdaptivePooledHaRNet(model)
    metadata = {
        "arm": arm,
        "model": f"harnet{context_seconds}",
        "context_seconds": context_seconds,
        "num_classes": int(num_classes),
        "checkpoint_sha256": actual_sha256,
        "pretrained_feature_tensors_loaded": loaded_tensors,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "encoder_parameters": sum(
            parameter.numel() for parameter in model.feature_extractor.parameters()
        ),
        "classifier_parameters": sum(
            parameter.numel() for parameter in model.classifier.parameters()
        ),
        "adaptive_temporal_pool": adaptive_temporal_pool,
    }
    return model, metadata


def build_harnet10(
    *,
    arm: str,
    upstream_root: Path,
    checkpoint: Path,
    expected_checkpoint_sha256: str,
    adaptive_temporal_pool: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Backward-compatible HaRNet10 constructor."""

    return build_harnet(
        arm=arm,
        upstream_root=upstream_root,
        checkpoint=checkpoint,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        context_seconds=10,
        adaptive_temporal_pool=adaptive_temporal_pool,
    )


def keep_frozen_encoder_in_eval(model: nn.Module, arm: str) -> None:
    """Prevent frozen encoder BatchNorm running-stat updates during training."""

    if arm == "pretrained_frozen":
        model.feature_extractor.eval()


def optimizer_parameter_groups(
    model: nn.Module,
    arm: str,
    encoder_learning_rate: float,
    classifier_learning_rate: float,
) -> list[dict[str, Any]]:
    if arm == "pretrained_frozen":
        groups = [
            {
                "name": "classifier",
                "params": list(model.classifier.parameters()),
                "lr": classifier_learning_rate,
            }
        ]
    else:
        groups = [
            {
                "name": "encoder",
                "params": list(model.feature_extractor.parameters()),
                "lr": encoder_learning_rate,
            },
            {
                "name": "classifier",
                "params": list(model.classifier.parameters()),
                "lr": classifier_learning_rate,
            },
        ]
    grouped = [parameter for group in groups for parameter in group["params"]]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len({id(parameter) for parameter in grouped}) != len(grouped):
        raise RuntimeError("HaRNet optimiser parameter groups overlap")
    if {id(parameter) for parameter in grouped} != {
        id(parameter) for parameter in trainable
    }:
        raise RuntimeError("HaRNet optimiser groups do not cover trainable parameters")
    return groups
