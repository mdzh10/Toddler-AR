import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toddler_segmenter import summary
from toddler_segmenter.groups import GROUPS, NOT_CLASSIFIED


def fake_predictions(groups, start=1.25):
    t = start + 0.5 * np.arange(len(groups))
    probs = np.full((len(groups), 4), 0.1)
    for i, g in enumerate(groups):
        probs[i, GROUPS.index(g)] = 0.7
    frame = pd.DataFrame(probs, columns=[f"prob_{g}" for g in GROUPS])
    frame.insert(0, "time_s", t)
    frame["group"] = groups
    frame["certainty"] = probs.max(1)
    return frame


def test_bouts_totals_minutes():
    groups = ["SED"] * 10 + ["LPA"] * 4 + ["SED"] * 6
    p = fake_predictions(groups)
    b = summary.bouts(p)
    assert list(b["group"]) == ["SED", "LPA", "SED"]
    assert list(b["duration_s"]) == [5.0, 2.0, 3.0]
    assert b["start_s"].iloc[0] == 1.0 and b["end_s"].iloc[-1] == 11.0
    t = summary.totals(p, b, recording_seconds=12.0).set_index("group")
    assert t.loc["SED", "minutes"] == pytest.approx(8 / 60)
    assert t.loc["SED", "bouts"] == 2
    assert t.loc[NOT_CLASSIFIED, "minutes"] == pytest.approx(2 / 60)
    m = summary.per_minute(p, 12.0)
    assert len(m) == 1 and m.loc[0, "SED"] == 8 and m.loc[0, NOT_CLASSIFIED] == pytest.approx(2.0)


def test_gap_splits_bouts():
    p = fake_predictions(["MVPA"] * 6)
    p.loc[3:, "time_s"] += 20.0
    assert len(summary.bouts(p)) == 2


def test_continuous_stretches():
    from toddler_segmenter.engine import continuous_stretches
    valid = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1], bool)
    assert continuous_stretches(valid, 3) == [(0, 3), (5, 10)]


WEIGHTS = Path(os.environ.get("TODDLER_AR_WEIGHTS", Path(__file__).resolve().parents[2] / "weights"))
UPSTREAM = Path(os.environ.get("TODDLER_AR_UPSTREAM", Path(__file__).resolve().parents[2] / "third_party" / "ssl-wearables"))


@pytest.mark.skipif(not (WEIGHTS / "manifest.json").exists() or not (UPSTREAM / "sslearning").exists(),
                    reason="trained weights or ssl-wearables not installed")
def test_engine_matches_inference_script():
    import torch
    from toddler_segmenter import engine, readers
    rng = np.random.default_rng(0)
    x = np.array([-0.5, -0.8, 0.2]) + rng.normal(0, 0.1, (100 * 120, 3))
    rec = readers.Recording("synthetic", x, 100.0, None, "npy", np.ones(len(x), bool))
    bank = engine.ModelBank(WEIGHTS, UPSTREAM, device="cpu", verify_checksums=False)
    seg = engine.segment(rec, bank, "harnet5_mstcnpp", fold_count=2)
    p = engine.predict_module
    a = p.resample_to_model_rate(x, 100, 3.0)
    c = p.prediction_centres(len(a), 250, 25)
    ref = p.predict(a, c, bank.folds(2), bank.manifest, bank.weights, bank.upstream, "harnet5_mstcnpp",
                    torch.device("cpu"), 10**9, 256, False)
    np.testing.assert_allclose(seg.predictions[[f"prob_{g}" for g in GROUPS]].to_numpy(), ref, atol=1e-6)
    np.testing.assert_allclose(seg.predictions["time_s"].to_numpy(), c / 50)
