from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from toddler_ar.deep_models import BehaviorMSTCNPP, trainable_parameters


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "harnet5_mstcnpp_final.yaml"
OUTPUT = ROOT / "30_harnet5_mstcnpp_final"


def test_feature_rate_scaled_official_mstcnpp_geometry() -> None:
    model = BehaviorMSTCNPP(
        input_channels=512,
        classes=5,
        channels=64,
        prediction_layers=4,
        refinement_layers=3,
        refinement_stages=3,
        dropout=0.5,
    )
    output = model(torch.zeros(1, 512, 101))
    assert output.shape == (4, 1, 5, 101)
    assert trainable_parameters(model) == 315_732
    assert model.temporal_radius == 45
    assert model.receptive_field == 91
    assert sum(isinstance(module, torch.nn.Dropout) for module in model.modules()) == 13


def test_experiment30_protocol_is_locked() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert config["upstream"]["commit"] == "f423a9e65f4ccb1cd7322eb9f94946a19e787993"
    assert config["data"]["feature_dimension"] == 512
    assert config["data"]["feature_grid_seconds"] == 0.5
    assert config["training"]["gradient_accumulation_blocks"] == 4
    assert config["training"]["scheduler_patience"] == 10
    assert config["training"]["early_stopping_patience"] == 35
    assert config["training"]["maximum_epochs"] == 300
    assert config["evaluation"]["raw_predictions_no_postprocessing"] is True


@pytest.mark.skipif(
    not (OUTPUT / "experiment_summary.json").exists(),
    reason="requires the trained Experiment 30 outputs",
)
def test_experiment30_artifact_is_complete_exact_and_refitted() -> None:
    summary = json.loads((OUTPUT / "experiment_summary.json").read_text(encoding="utf-8"))
    validation = json.loads((OUTPUT / "independent_validation.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["subjects"] == 48
    assert summary["oof_predictions"] == 112_583
    assert summary["exact_final_common_grid"]["status"] == "PASS"
    assert summary["locked_epochs"] == [32, 39, 32, 40, 19]
    assert summary["full_outer_refit"] is True
    assert summary["raw_predictions_no_postprocessing"] is True
    assert validation["status"] == "PASS"
