from pathlib import Path

import numpy as np
import pytest
import torch

from toddler_ar.deep_data import SubjectTimeline
from toddler_ar.harnet import (
    HaRNetWindowDataset,
    build_harnet,
    build_harnet10,
    optimizer_parameter_groups,
    resample_timeline_for_harnet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "third_party" / "ssl-wearables"
CHECKPOINT = UPSTREAM_ROOT / "model_check_point" / "mtl_best.mdl"
CHECKPOINT_SHA256 = "c64f9135d99e2dcdfc9ae7cc0672f2bcc438df9ceb8215665882f92cddd162a6"
HARNET5_CHECKPOINT = UPSTREAM_ROOT / "model_check_point" / "mtl_5_best.mdl"
HARNET5_CHECKPOINT_SHA256 = (
    "74ffaefbafb467b7253d121ef71fe734ee03bc802ba33c33a6aa1aef7f91de5e"
)
needs_upstream = pytest.mark.skipif(
    not UPSTREAM_ROOT.exists(), reason="third_party/ssl-wearables not installed"
)


def _timeline(samples: int = 1000) -> SubjectTimeline:
    time = np.arange(samples, dtype=np.float32) / 50.0
    acceleration = np.column_stack((time, np.ones(samples), -np.ones(samples))).astype(
        np.float32
    )
    behaviour = (np.arange(samples) // 50 % 5).astype(np.int64)
    transient = np.zeros(samples, dtype=np.int64)
    valid = np.ones(samples, dtype=bool)
    return SubjectTimeline("example", acceleration, behaviour, transient, valid)


def test_harnet_resampling_and_native_window_contract():
    timeline = resample_timeline_for_harnet(_timeline(), clip_g=3.0)
    assert timeline.acceleration.shape == (600, 3)
    assert np.max(np.abs(timeline.acceleration)) <= 3.0
    dataset = HaRNetWindowDataset({"example": timeline})
    assert dataset.length == 300
    assert dataset.hop == 150
    x, target = dataset[0]
    assert x.shape == (3, 300)
    assert target.item() == timeline.behaviour[150]


def test_harnet_common_prediction_grid_uses_requested_centres():
    timeline = resample_timeline_for_harnet(_timeline(2000), clip_g=3.0)
    dataset = HaRNetWindowDataset(
        {"example": timeline},
        hop_samples=15,
        common_edge_half_samples=225,
    )
    centres = [start + dataset.length // 2 for _, start in dataset.index]
    assert centres[:3] == [225, 240, 255]
    assert np.all(np.diff(centres) == 15)
    assert centres[-1] < timeline.behaviour.size - 225


def test_harnet_50hz_window_contract():
    timeline = resample_timeline_for_harnet(
        _timeline(2000), source_hz=50, target_hz=50, clip_g=3.0
    )
    dataset = HaRNetWindowDataset(
        {"example": timeline}, sampling_hz=50, context_seconds=10
    )
    assert dataset.length == 500
    assert dataset.hop == 250
    x, target = dataset[0]
    assert x.shape == (3, 500)
    assert target.item() == timeline.behaviour[250]


@torch.no_grad()
@needs_upstream
def test_harnet5_finetuned_50hz_contract():
    timeline = resample_timeline_for_harnet(
        _timeline(2000), source_hz=50, target_hz=50, clip_g=3.0
    )
    dataset = HaRNetWindowDataset(
        {"example": timeline}, sampling_hz=50, context_seconds=5
    )
    assert dataset.length == 250
    assert dataset.hop == 125
    model, metadata = build_harnet(
        arm="pretrained_finetune",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=HARNET5_CHECKPOINT,
        expected_checkpoint_sha256=HARNET5_CHECKPOINT_SHA256,
        context_seconds=5,
        adaptive_temporal_pool=True,
    )
    model.eval()
    assert model(torch.zeros(2, 3, 250)).shape == (2, 5)
    assert metadata["model"] == "harnet5"
    assert metadata["context_seconds"] == 5
    assert metadata["pretrained_feature_tensors_loaded"] > 0
    groups = optimizer_parameter_groups(model, "pretrained_finetune", 1e-4, 1e-3)
    assert [group["name"] for group in groups] == ["encoder", "classifier"]


@torch.no_grad()
@needs_upstream
def test_pinned_harnet10_checkpoint_and_arm_contracts():
    torch.manual_seed(20260812)
    scratch, scratch_meta = build_harnet10(
        arm="scratch",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=CHECKPOINT,
        expected_checkpoint_sha256=CHECKPOINT_SHA256,
    )
    torch.manual_seed(20260812)
    pretrained, pretrained_meta = build_harnet10(
        arm="pretrained_finetune",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=CHECKPOINT,
        expected_checkpoint_sha256=CHECKPOINT_SHA256,
    )
    assert list(scratch.state_dict()) == list(pretrained.state_dict())
    assert scratch_meta["total_parameters"] == pretrained_meta["total_parameters"]
    assert pretrained_meta["pretrained_feature_tensors_loaded"] > 0
    assert scratch_meta["pretrained_feature_tensors_loaded"] == 0
    assert scratch(torch.zeros(2, 3, 300)).shape == (2, 5)
    groups = optimizer_parameter_groups(pretrained, "pretrained_finetune", 1e-4, 1e-3)
    assert [group["name"] for group in groups] == ["encoder", "classifier"]


@needs_upstream
def test_frozen_harnet_encoder_is_not_trainable():
    model, metadata = build_harnet10(
        arm="pretrained_frozen",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=CHECKPOINT,
        expected_checkpoint_sha256=CHECKPOINT_SHA256,
    )
    assert metadata["trainable_parameters"] == metadata["classifier_parameters"]
    assert not any(parameter.requires_grad for parameter in model.feature_extractor.parameters())
    groups = optimizer_parameter_groups(model, "pretrained_frozen", 1e-4, 1e-3)
    assert [group["name"] for group in groups] == ["classifier"]


@torch.no_grad()
@needs_upstream
def test_adaptive_pool_is_native_identity_and_accepts_50hz_windows():
    torch.manual_seed(20260812)
    native, _ = build_harnet10(
        arm="scratch",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=CHECKPOINT,
        expected_checkpoint_sha256=CHECKPOINT_SHA256,
    )
    torch.manual_seed(20260812)
    adapted, metadata = build_harnet10(
        arm="scratch",
        upstream_root=UPSTREAM_ROOT,
        checkpoint=CHECKPOINT,
        expected_checkpoint_sha256=CHECKPOINT_SHA256,
        adaptive_temporal_pool=True,
    )
    native.eval()
    adapted.eval()
    native_input = torch.randn(2, 3, 300)
    assert torch.equal(native(native_input), adapted(native_input))
    assert adapted(torch.randn(2, 3, 500)).shape == (2, 5)
    assert metadata["adaptive_temporal_pool"] is True
