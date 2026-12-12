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
    seg = engine.segment(rec, bank, "paper", fold_count=2)
    p = engine.predict_module
    a = p.resample_to_model_rate(x, 100, 3.0)
    c = p.prediction_centres(len(a), 250, 25)
    ref = p.predict(a, c, bank.folds(2), bank.manifest, bank.weights, bank.upstream, "harnet5_mstcnpp",
                    torch.device("cpu"), 10**9, 256, False)
    np.testing.assert_allclose(seg.predictions[[f"prob_{g}" for g in GROUPS]].to_numpy(), ref, atol=1e-6)
    np.testing.assert_allclose(seg.predictions["time_s"].to_numpy(), c / 50)


def test_combine_geometric_and_mean():
    from toddler_segmenter.engine import combine
    a = np.array([[0.7, 0.1, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]])
    b = np.array([[0.4, 0.4, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1]])
    mean = combine({"a": a, "b": b}, {"a": 1.0, "b": 1.0}, "mean")
    np.testing.assert_allclose(mean, (a + b) / 2)
    geo = combine({"a": a, "b": b}, {"a": 1.0, "b": 1.0}, "geometric")
    expected = np.sqrt(a * b)
    np.testing.assert_allclose(geo, expected / expected.sum(1, keepdims=True))


def test_mono_chunks_cover_every_token():
    from toddler_segmenter.engine import mono_chunk_starts
    for length in (5, 119, 120, 500, 2391):
        cover = np.zeros(length, int)
        for s in mono_chunk_starts(length, 119, 60):
            cover[s:s + 119] += 1
        assert (cover > 0).all()


def test_official_stft_matches_script_37():
    from toddler_segmenter.engine import official_stft
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.3, (25 * 41, 3)).astype(np.float32)
    tokens = official_stft(x)
    assert tokens.shape == (40, 78)
    # first token: |FFT| of the Hann-windowed first 50 samples, axis by axis
    import torch
    w = torch.hann_window(50).numpy()
    manual = np.concatenate([np.abs(np.fft.rfft(x[:50, axis] * w)) for axis in range(3)])
    np.testing.assert_allclose(tokens[0].reshape(3, 26).ravel(), manual, rtol=1e-4, atol=1e-5)


def test_raw_chunking_reads_each_centre_once():
    import torch
    from toddler_segmenter.engine import raw_mstcnpp_probabilities

    class Echo(torch.nn.Module):  # returns logits that encode the input position
        def forward(self, x):
            n = x.shape[-1]
            logits = torch.zeros(x.shape[0], 4, n)
            logits[:, 0] = x[:, 0] * 10
            return [logits]

    n = 20000
    signal = np.zeros((n, 3), np.float32)
    signal[:, 0] = np.linspace(-1, 1, n)
    centres = np.arange(125, n - 125, 25)
    out = raw_mstcnpp_probabilities(Echo(), signal, centres, np.zeros(3), np.ones(3), 8192, 4096,
                                    torch.device("cpu"))
    assert np.isfinite(out).all()
    # probability of class 0 must increase with position (each centre read at its own sample)
    assert (np.diff(out[:, 0]) >= -1e-6).all()
