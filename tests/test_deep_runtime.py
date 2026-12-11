from pathlib import Path

import numpy as np
import pytest
import torch

from toddler_ar.deep_data import (
    IGNORE_INDEX,
    SubjectTimeline,
    TimelineWindowDataset,
    load_frozen_timing_split,
)
from toddler_ar.deep_models import (
    BehaviorMSTCNPP,
    LiteratureResNetBiLSTM,
    MultiTaskDSUNet,
    MultiTaskMSTCNPP,
    MultiTaskResBiLSTM,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (PROJECT_ROOT / "03_subject_splits" / "outer_folds.csv").exists(),
    reason="requires the study split manifests from script 03",
)
def test_frozen_timing_split_is_subject_disjoint():
    split = load_frozen_timing_split(
        PROJECT_ROOT / "03_subject_splits" / "outer_folds.csv",
        PROJECT_ROOT / "03_subject_splits" / "inner_folds.csv",
        outer_test_fold=0,
        inner_validation_fold=0,
    )
    assert len(split.train_subjects) == 25
    assert len(split.validation_subjects) == 13
    assert len(split.outer_test_subjects) == 10
    assert not (set(split.train_subjects) & set(split.validation_subjects))
    assert not (set(split.train_subjects) & set(split.outer_test_subjects))
    assert not (set(split.validation_subjects) & set(split.outer_test_subjects))


def test_window_dataset_uses_exact_half_length_hop_and_center_label():
    samples = 600
    behaviour = np.zeros(samples, dtype=np.int64)
    behaviour[75] = 4
    transient = np.zeros(samples, dtype=np.int64)
    transient[75] = 1
    timeline = SubjectTimeline(
        subject_id="example",
        acceleration=np.zeros((samples, 3), dtype=np.float32),
        behaviour=behaviour,
        transient=transient,
        valid=np.ones(samples, dtype=bool),
    )
    dataset = TimelineWindowDataset(
        {"example": timeline},
        context_seconds=3,
        sampling_hz=50,
        mean=(0.0, 0.0, 0.0),
        standard_deviation=(1.0, 1.0, 1.0),
        dense=False,
    )
    assert dataset.length == 150
    assert dataset.hop == 75
    x, label, transient_label = dataset[0]
    assert x.shape == (3, 150)
    assert label.item() == 4
    assert transient_label.item() == 1


def test_common_grid_matches_frozen_half_second_prediction_timestamps():
    samples = 1200
    timeline = SubjectTimeline(
        subject_id="example",
        acceleration=np.zeros((samples, 3), dtype=np.float32),
        behaviour=np.zeros(samples, dtype=np.int64),
        transient=np.zeros(samples, dtype=np.int64),
        valid=np.ones(samples, dtype=bool),
    )
    dataset = TimelineWindowDataset(
        {"example": timeline},
        context_seconds=3,
        sampling_hz=50,
        mean=(0.0, 0.0, 0.0),
        standard_deviation=(1.0, 1.0, 1.0),
        dense=False,
        hop_samples=25,
        common_edge_half_samples=375,
    )
    centers = [start + dataset.length // 2 for _, start in dataset.index]
    assert centers[:3] == [375, 400, 425]
    assert centers[-1] < samples - 375
    assert np.all(np.diff(centers) == 25)


def test_dense_dataset_masks_invalid_labels():
    samples = 300
    valid = np.ones(samples, dtype=bool)
    valid[10:20] = False
    timeline = SubjectTimeline(
        subject_id="example",
        acceleration=np.zeros((samples, 3), dtype=np.float32),
        behaviour=np.zeros(samples, dtype=np.int64),
        transient=np.zeros(samples, dtype=np.int64),
        valid=valid,
    )
    dataset = TimelineWindowDataset(
        {"example": timeline},
        context_seconds=3,
        sampling_hz=50,
        mean=(0.0, 0.0, 0.0),
        standard_deviation=(1.0, 1.0, 1.0),
        dense=True,
    )
    _, behaviour, transient = dataset[0]
    assert torch.all(behaviour[10:20] == IGNORE_INDEX)
    assert torch.all(transient[10:20] == IGNORE_INDEX)


def test_dense_prediction_dataset_requires_valid_center_when_requested():
    samples = 500
    valid = np.ones(samples, dtype=bool)
    valid[75] = False
    timeline = SubjectTimeline(
        subject_id="example",
        acceleration=np.zeros((samples, 3), dtype=np.float32),
        behaviour=np.zeros(samples, dtype=np.int64),
        transient=np.zeros(samples, dtype=np.int64),
        valid=valid,
    )
    dataset = TimelineWindowDataset(
        {"example": timeline},
        context_seconds=3,
        sampling_hz=50,
        mean=(0.0, 0.0, 0.0),
        standard_deviation=(1.0, 1.0, 1.0),
        dense=True,
        hop_samples=25,
        require_center_valid=True,
    )
    centers = [start + dataset.length // 2 for _, start in dataset.index]
    assert 75 not in centers


@torch.no_grad()
def test_resbilstm_multitask_shapes():
    output = MultiTaskResBiLSTM()(torch.randn(2, 3, 150))
    assert output["behaviour"].shape == (2, 5)
    assert output["transient"].shape == (2, 2)


@torch.no_grad()
def test_literature_resnet_bilstm_has_true_residual_cnn_and_expected_shape():
    model = LiteratureResNetBiLSTM()
    output = model(torch.randn(2, 3, 150))
    assert output.shape == (2, 5)
    assert model.residual.main_1.convolution.kernel_size == (2, 2)
    assert model.residual.shortcut.convolution.stride == (2, 2)
    assert model.bilstm.hidden_size == 64
    assert model.bilstm.bidirectional


@torch.no_grad()
def test_mstcnpp_multitask_shapes():
    model = MultiTaskMSTCNPP(channels=16, layers=3, stages=2)
    output = model(torch.randn(2, 3, 150))
    assert output["behaviour"].shape == (2, 2, 5, 150)
    assert output["transient"].shape == (2, 2, 2, 150)


@torch.no_grad()
def test_mstcnpp_behavior_only_shapes():
    model = BehaviorMSTCNPP(
        channels=16,
        prediction_layers=3,
        refinement_layers=2,
        refinement_stages=1,
    )
    output = model(torch.randn(2, 3, 150))
    assert output.shape == (2, 2, 5, 150)


def test_canonical_mstcnpp_geometry_matches_toddler_bout_scale():
    model = BehaviorMSTCNPP()
    assert model.temporal_radius == 205
    assert model.receptive_field == 411
    assert model.refinement_stages == 3


@torch.no_grad()
def test_dsunet_multitask_shapes_for_benchmark_lengths():
    model = MultiTaskDSUNet(base_channels=8, depth=3)
    for length in (150, 750):
        output = model(torch.randn(2, 3, length))
        assert output["behaviour"].shape == (1, 2, 5, length)
        assert output["transient"].shape == (1, 2, 2, length)
