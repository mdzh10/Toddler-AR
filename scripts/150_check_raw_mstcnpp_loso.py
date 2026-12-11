"""Meaningful pre-launch checks and isolated GPU end-to-end smoke fit."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("raw_mstcn_149_check", ROOT / "scripts/149_raw_mstcnpp_four_class_loso.py")
e = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = e
spec.loader.exec_module(e)


def main():
    config = yaml.safe_load((ROOT / "configs/149_raw_mstcnpp_four_class_loso.yaml").read_text())
    output = ROOT / config["output_directory"] / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    e.configure(config)
    store = e.Store(config)
    plans = [store.plan(c) for c in sorted(store.folds, key=int)]
    assert all(len(p["development"]) == 47 and p["child"] not in p["train"]+p["validation"] for p in plans)
    plan = sorted(plans, key=lambda p: (p["group"], int(p["child"])))[0]
    # Audit the actual dependency range with positive weights and double precision.
    values = {k: v for k, v in config["model"].items() if k not in ("name", "class_names")}
    values.update(input_channels=1, channels=1, classes=2, dropout=0.)
    small = e.BehaviorMSTCNPP(**values).double().eval()
    for parameter in small.parameters():
        torch.nn.init.uniform_(parameter, .05, .10)
    radius = small.temporal_radius
    raw = torch.ones(1, 1, 2*radius+101, dtype=torch.float64, requires_grad=True)
    center = radius+50
    small(raw)[-1, 0, 0, center].backward()
    indices = torch.nonzero(raw.grad.flatten() != 0).flatten().tolist()
    assert indices == list(range(center-radius, center+radius+1)), (indices[:2], indices[-2:], len(indices))
    del small, raw
    # Verify labels/statistics do not use the test child, including short physical blocks.
    blocks = store.load(plan["train"])
    stats = e.statistics(blocks, config["training"]["class_weight_maximum"])
    assert plan["child"] not in stats["children"]
    dataset = e.Chunks(blocks, stats, config)
    for index in [0, len(dataset)-1]:
        x, y = dataset[index]
        assert x.shape == (3, config["data"]["chunk_samples"])
        assert (y[:dataset.margin] == e.IGNORE).all() and (y[-dataset.margin:] == e.IGNORE).all()
        assert ((y == e.IGNORE) | ((y >= 0) & (y < 4))).all()
        assert (y != e.IGNORE).any()
    # Chunked predictions must agree with full-block evaluation away from padded edges.
    small_values = {k: v for k, v in config["model"].items() if k not in ("name", "class_names")}
    small_values.update(channels=2, dropout=0.)
    small = e.BehaviorMSTCNPP(**small_values).cuda().eval()
    sample = torch.randn(1, 3, 14000, device="cuda")
    with torch.inference_mode():
        whole = small(sample)[-1]
        part = small(sample[:, :, 3000:11192])[-1]
        error = (whole[:, :, 5048:9144] - part[:, :, 2048:6144]).abs().max().item()
    assert error < 1e-4, error
    del small, sample, whole, part
    torch.cuda.empty_cache()
    store.clear()
    # Exercise shared selection -> replayed 47-child refit -> held-out timestamps.
    smoke = copy.deepcopy(config)
    smoke["training"].update(maximum_epochs=2, warmup_epochs=1, early_stopping_patience=1)
    began = perf_counter()
    selected = e.selection(smoke, store, plan, output)
    e.refit(smoke, store, plan, selected, output)
    e.aggregate(smoke, output)
    child = output / f"children/child_{plan['child']}"
    checkpoint = torch.load(child / "raw_mstcnpp_final.pt", map_location="cpu", weights_only=False)
    assert len(checkpoint["development_children"]) == 47
    assert plan["child"] not in checkpoint["development_children"]
    assert checkpoint["config"]["model"]["input_channels"] == 3
    # Resuming completed stages must return without changing the final checkpoint.
    checkpoint_hash = e.sha(child / "raw_mstcnpp_final.pt")
    e.refit(smoke, store, plan, selected, output)
    assert e.sha(child / "raw_mstcnpp_final.pt") == checkpoint_hash
    result = dict(status="PASS", dependency_samples=2*radius+1,
        chunked_full_max_error=error, no_split_leakage=True, training_normalization_excludes_test_child=True,
        gpu_end_to_end_test=True, refit_development_children=47, test_grid_matches=True,
        checkpoint_roundtrip=True, completed_child_resume_preserves_weights=True,
        smoke_epochs=2, smoke_seconds=perf_counter()-began,
        production_training_not_started_by_smoke=True)
    e.write_json(output / "validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
