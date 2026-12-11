"""Checks that the inference script reproduces the paper's preprocessing and grid."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from toddler_ar.deep_models import BehaviorMSTCNPP
from toddler_ar.timeline import resample_continuous_timeline

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("predict", ROOT / "inference" / "predict.py")
predict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(predict)


def test_prediction_grid_matches_experiment61_block_rule() -> None:
    window, hop, half = 250, 25, 125
    for n in (250, 251, 274, 275, 1000, 12345):
        start, stop = 0, n
        first_centre = ((start + half + hop - 1) // hop) * hop
        starts = np.arange(first_centre - start - half, (stop - start) - window + 1, hop)
        expected = start + starts + half
        assert np.array_equal(predict.prediction_centres(n, window, hop), expected)
    assert len(predict.prediction_centres(249, window, hop)) == 0


def test_resampling_matches_training_timeline_and_clips() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 2, size=(3001, 3))
    lookup = np.zeros(1, dtype=np.int8)
    reference = resample_continuous_timeline(
        raw, np.zeros(len(raw), dtype=np.int64), 100, 50, lookup, lookup
    ).accel
    output = predict.resample_to_model_rate(raw, 100, 3.0)
    assert np.array_equal(output, np.clip(reference, -3.0, 3.0))
    assert output.dtype == np.float32 and np.abs(output).max() <= 3.0


def test_chunked_mstcnpp_equals_single_pass() -> None:
    torch.manual_seed(0)
    model = BehaviorMSTCNPP(
        input_channels=512, channels=64, prediction_layers=4, refinement_layers=3,
        refinement_stages=3, kernel_size=3, dropout=0.5, classes=4,
    ).eval()
    features = np.random.default_rng(1).normal(size=(700, 512)).astype(np.float32)
    whole = predict.mstcnpp_probabilities(model, features, torch.device("cpu"))
    margin = model.temporal_radius
    pieces = []
    for begin, end in predict.chunks(len(features), 97):
        low, high = max(0, begin - margin), min(len(features), end + margin)
        part = predict.mstcnpp_probabilities(model, features[low:high], torch.device("cpu"))
        pieces.append(part[begin - low : begin - low + (end - begin)])
    assert np.allclose(np.concatenate(pieces), whole, atol=1e-6)
