"""Four-class LOSO error analysis on locked common support; no model fitting."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import confusion_matrix
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "74_four_class_loso_error_analysis"
H5 = ROOT / "57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5"
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
COLORS = ["#915cb6", "#3977b6", "#dc9a28", "#ce4d45"]
KEYS = ["subject_id", "center_sample_50hz"]
PRIMARY = "HARNet5+MS-TCN++"
DEEP = {
    "HARNet5 pretrained": "61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv",
    PRIMARY: "62_harnet5_mstcnpp_four_class_loso/harnet5_mstcnpp_loso_oof_predictions.csv",
    "MonoSelfPAB": "63_monoselfpab_four_class_loso/monoselfpab_loso_oof_predictions.csv",
    "HARNet5 scratch": "68_harnet5_scratch_four_class_loso/harnet5_scratch_loso_oof_predictions.csv"}
# The analyses reported in the paper were run with additional exploratory models that are
# not reported. One of them came directly after REPLAY_AFTER in this model order. Bootstrap
# intervals share one random stream across models, and the number of draws per model does
# not depend on its predictions, so its draws are replayed to reproduce every reported
# interval exactly. The other exploratory models came last and did not affect any reported value.
REPLAY_AFTER = "MonoSelfPAB"
DESCRIPTORS = ["dynamic_rms_g", "mean_enmo_g", "mean_jerk_g_per_s", "orientation_variance",
               "dominant_frequency_hz", "spectral_entropy"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for b in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(b)
    return digest.hexdigest()


def json_write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def fine_names():
    spec = yaml.safe_load((ROOT / "configs/labels.yaml").read_text())
    # ONLY names and transient flags are used; class_id in this file is FIVE-class.
    return {int(k): v["name"] for k, v in spec["fine_labels"].items()}


def inputs():
    frames, sources = {}, {}
    reference = pd.read_csv(ROOT / DEEP[PRIMARY]).sort_values(KEYS).reset_index(drop=True)
    for path in sorted((ROOT / "60_classical_four_class_loso/out").glob("predictions_*.parquet")):
        data = pd.read_parquet(path)
        data = data[data.context_s.eq(data.selected_context_s)].copy()
        model = data.model.iloc[0]
        frame = pd.DataFrame({"subject_id": data.subject_id, "center_sample_50hz": data.center_sample,
            "y_true": data.y_true.map({0: 1, 1: 2, 2: 3, 3: 0}),
            "y_pred": data.y_pred.map({0: 1, 1: 2, 2: 3, 3: 0}), "fine_label": data.fine})
        for name in NAMES:
            frame[f"prob_{name}"] = data[f"p_{name}"].to_numpy()
        frame = frame.sort_values(KEYS).reset_index(drop=True)
        assert len(frame) == 110582 and not frame.duplicated(KEYS).any()
        frames[model] = frame
        sources[model] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
    assert len(frames) == 3
    common = next(iter(frames.values()))[KEYS]
    reference = common.merge(reference, on=KEYS, validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
    assert len(reference) == 110582 and reference.subject_id.nunique() == 48
    for name, relative in DEEP.items():
        path = ROOT / relative
        data = pd.read_csv(path)
        assert len(data) == 112583 and data.subject_id.nunique() == 48 and not data.duplicated(KEYS).any(), (name, len(data))
        frame = common.merge(data, on=KEYS, validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
        frames[name] = frame
        sources[name] = {"path": relative, "sha256": sha256(path)}
    for name, frame in frames.items():
        pd.testing.assert_frame_equal(frame[KEYS + ["y_true", "fine_label"]], reference[KEYS + ["y_true", "fine_label"]], check_dtype=False)
        probability = frame[[f"prob_{n}" for n in NAMES]].to_numpy()
        assert np.isfinite(probability).all() and np.allclose(probability.sum(1), 1, atol=2e-5)
        assert np.array_equal(probability.argmax(1), frame.y_pred), name
    return reference, frames, sources


def signal_descriptors(windows):
    windows = np.asarray(windows, dtype=np.float64)
    magnitude = np.linalg.norm(windows, axis=2)
    centered = windows - windows.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(centered ** 2, axis=2), axis=1))
    unit = windows / np.maximum(magnitude[:, :, None], 1e-12)
    frequency, psd = welch(windows, fs=50, axis=1, nperseg=250, noverlap=0, detrend="constant")
    psd = psd.sum(axis=2)
    band = (frequency >= .4) & (frequency <= 10)
    p = psd[:, band]
    total = p.sum(1)
    normalized = np.divide(p, total[:, None], out=np.zeros_like(p), where=total[:, None] > 1e-16)
    entropy = -np.sum(normalized * np.log(np.maximum(normalized, 1e-30)), axis=1) / np.log(p.shape[1])
    dominant = frequency[band][np.argmax(p, axis=1)]
    dominant[(total < 1e-12) | (rms < 1e-4)] = np.nan
    entropy[total < 1e-12] = np.nan
    return {"dynamic_rms_g": rms, "mean_enmo_g": np.maximum(magnitude - 1, 0).mean(1),
        "mean_jerk_g_per_s": (np.linalg.norm(np.diff(windows, axis=1), axis=2) * 50).mean(1),
        "orientation_variance": 1 - np.linalg.norm(unit.mean(1), axis=1),
        "dominant_frequency_hz": dominant, "spectral_entropy": entropy,
        "vector_magnitude_std_g": magnitude.std(1), "mean_vector_magnitude_g": magnitude.mean(1),
        "above_3g_sample_fraction": np.any(np.abs(windows) > 3, axis=2).mean(1),
        "mean_x_g": windows[:, :, 0].mean(1), "mean_y_g": windows[:, :, 1].mean(1), "mean_z_g": windows[:, :, 2].mean(1)}


def nearest_distance(centers, boundaries):
    if not len(boundaries):
        return np.full(len(centers), np.inf)
    ix = np.searchsorted(boundaries, centers)
    before = boundaries[np.maximum(ix - 1, 0)]
    after = boundaries[np.minimum(ix, len(boundaries) - 1)]
    return np.minimum(np.abs(centers - before), np.abs(centers - after)) / 50.0


def enrich(reference):
    names = fine_names()
    block_records = {}
    import glob
    for path in glob.glob(str(ROOT / "11_tal_repository_adapter_audit/full_cache/annotations/outer_fold_*_sealed_test.json")):
        for block, rec in json.loads(Path(path).read_text())["database"].items():
            block_records[block] = (int(rec["source_start_sample"]), int(rec["source_end_sample_exclusive"]))
    parts = []
    with h5py.File(H5, "r") as handle:
        for subject, group in reference.groupby("subject_id", sort=True):
            frame = group.copy()
            source = handle["W1"][str(subject)]
            xyz = source["X_raw"][:].astype(np.float64)
            labels = source["y_behavior"][:].astype(int)
            fine = source["y_orig"][:].astype(int)
            valid = source["valid_mask"][:].astype(bool)
            centers = frame.center_sample_50hz.to_numpy(dtype=np.int64)
            assert np.array_equal(labels[centers], frame.y_true) and np.array_equal(fine[centers], frame.fine_label)
            assert valid[centers].all()
            desc = []
            for begin in range(0, len(centers), 256):
                c = centers[begin:begin + 256]
                window = xyz[c[:, None] + np.arange(-125, 125)[None, :]]
                desc.append(pd.DataFrame(signal_descriptors(window)))
            descriptor = pd.concat(desc, ignore_index=True)
            for col in descriptor:
                frame[col] = descriptor[col].to_numpy()
            for seconds in (3, 5, 15):
                half = int(seconds * 50 / 2)
                counts = np.stack([np.r_[0, np.cumsum((labels == k) & valid)][centers + half] -
                                   np.r_[0, np.cumsum((labels == k) & valid)][centers - half] for k in range(4)], axis=1)
                den = counts.sum(1)
                truth = frame.y_true.to_numpy(dtype=int)
                frame[f"purity_{seconds}s"] = counts[np.arange(len(frame)), truth] / den
                frame[f"valid_fraction_{seconds}s"] = den / (2 * half)
                if seconds == 5:
                    majority = counts.argmax(1)
                    tied_true = counts[np.arange(len(frame)), truth] == counts.max(1)
                    majority[tied_true] = truth[tied_true]
                    frame["majority_class_5s"] = majority
            assert np.allclose(frame.purity_3s, frame.window_purity_3s, atol=1e-12)
            frame["fine_activity"] = frame.fine_label.map(names)
            for block, indexes in frame.groupby("block_id").groups.items():
                start, stop = block_records[block]
                c = frame.loc[indexes, "center_sample_50hz"].to_numpy(dtype=int)
                assert np.all(c - 375 >= start) and np.all(c + 375 <= stop)
                y, v, f = labels[start:stop], valid[start:stop], fine[start:stop]
                transitions = np.flatnonzero((y[1:] != y[:-1]) & v[1:] & v[:-1]) + start + 1
                fine_transitions = np.flatnonzero((f[1:] != f[:-1]) & v[1:] & v[:-1]) + start + 1
                frame.loc[indexes, "transition_distance_s"] = nearest_distance(c, transitions)
                frame.loc[indexes, "fine_transition_distance_s"] = nearest_distance(c, fine_transitions)
                edges = np.r_[start, np.flatnonzero((y[1:] != y[:-1]) | (v[1:] != v[:-1])) + start + 1, stop]
                idx = np.searchsorted(edges, c, side="right") - 1
                frame.loc[indexes, "bout_start_sample"] = edges[idx]
                frame.loc[indexes, "bout_end_sample"] = edges[idx + 1]
                frame.loc[indexes, "bout_duration_s"] = (edges[idx + 1] - edges[idx]) / 50
                frame.loc[indexes, "block_start_sample"] = start
                frame.loc[indexes, "block_end_sample"] = stop
            frame["row_id"] = frame.index.to_numpy(dtype=int)
            parts.append(frame)
            print(f"Signal/context descriptors: child {subject}, {len(frame)} timestamps", flush=True)
    output = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    assert np.array_equal(output.row_id, np.arange(len(reference)))
    return output


def bootstrap(values, rng, replicates=10000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    samples = values[rng.integers(0, len(values), size=(replicates, len(values)))].mean(1)
    return float(values.mean()), *np.quantile(samples, [.025, .975]).tolist()


def replay_draws(lengths, rng, replicates=10000):
    """Advance rng exactly as bootstrap() does for arrays of these lengths (see REPLAY_AFTER)."""
    for n in lengths:
        if n:
            rng.integers(0, n, size=(replicates, n))


def confusion_and_metrics(meta, frames):
    rng = np.random.default_rng(20261019)
    confusion_rows, class_rows, participant_rows, fine_rows = [], [], [], []
    for model, data in frames.items():
        draws = []
        child_cm = []
        for subject, indexes in meta.groupby("subject_id").groups.items():
            truth = meta.loc[indexes, "y_true"].to_numpy(dtype=int)
            pred = data.loc[indexes, "y_pred"].to_numpy(dtype=int)
            cm = confusion_matrix(truth, pred, labels=np.arange(4))
            child_cm.append((subject, cm))
            support = cm.sum(1)
            denominator = cm.sum(1) + cm.sum(0)
            f1 = np.divide(2 * cm.diagonal(), denominator, out=np.zeros(4), where=denominator > 0)
            participant_rows.append({"model": model, "subject_id": subject, "macro_f1": f1[support > 0].mean(),
                "accuracy": np.trace(cm) / cm.sum(), "errors": cm.sum() - np.trace(cm), "timestamps": cm.sum()})
        pooled = sum((cm for _, cm in child_cm), np.zeros((4, 4), dtype=int))
        for true in range(4):
            eligible = [(s, cm) for s, cm in child_cm if cm[true].sum() > 0]
            rec = np.array([cm[true, true] / cm[true].sum() for s, cm in eligible])
            prec = np.array([cm[true, true] / cm[:, true].sum() if cm[:, true].sum() else 0 for s, cm in eligible])
            f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(rec), where=prec + rec > 0)
            draws.append(int(np.isfinite(f1).sum()))
            _, f1_lo, f1_hi = bootstrap(f1, rng)
            class_rows.append({"model": model, "class_id": true, "class_name": NAMES[true], "children_with_true_class": len(eligible),
                "true_timestamps": pooled[true].sum(), "true_minutes": pooled[true].sum() / 120,
                "recall": rec.mean(), "precision": prec.mean(), "f1": f1.mean(),
                "f1_ci_lo": f1_lo, "f1_ci_hi": f1_hi})
            for pred in range(4):
                rates = [cm[true, pred] / cm[true].sum() for s, cm in eligible]
                draws.append(int(np.isfinite(rates).sum()))
                mean, lo, hi = bootstrap(rates, rng)
                confusion_rows.append({"model": model, "true_class": NAMES[true], "predicted_class": NAMES[pred],
                    "true_id": true, "predicted_id": pred, "count": pooled[true, pred],
                    "minutes": pooled[true, pred] / 120, "pooled_row_rate": pooled[true, pred] / pooled[true].sum(),
                    "child_mean_row_rate": mean, "ci_lo": lo, "ci_hi": hi, "children_with_true_class": len(eligible),
                    "children_with_cell": sum(cm[true, pred] > 0 for s, cm in eligible)})
        for fine, indexes in meta.groupby("fine_label").groups.items():
            local = meta.loc[indexes]
            predictions = data.loc[indexes, "y_pred"]
            for pred in range(4):
                count = int(predictions.eq(pred).sum())
                rates = [data.loc[ix, "y_pred"].eq(pred).mean() for _, ix in local.groupby("subject_id").groups.items()]
                fine_rows.append({"model": model, "fine_label": fine, "fine_activity": local.fine_activity.iloc[0],
                    "true_class": NAMES[int(local.y_true.iloc[0])], "predicted_class": NAMES[pred],
                    "children": local.subject_id.nunique(), "support_timestamps": len(local), "count": count,
                    "pooled_prediction_rate": count / len(local), "child_mean_prediction_rate": np.mean(rates),
                    "interpretation": "four-class prediction conditional on fine activity; not fine-activity classification"})
        if model == REPLAY_AFTER:
            replay_draws(draws, rng)
    return pd.DataFrame(confusion_rows), pd.DataFrame(class_rows), pd.DataFrame(participant_rows), pd.DataFrame(fine_rows)


def context_contrasts(meta, frames):
    rng = np.random.default_rng(20261019)
    definitions = {
        "Near vs far transition": (meta.transition_distance_s.le(1), meta.transition_distance_s.gt(5)),
        "Mixed vs pure 5-s window": (meta.purity_5s.lt(1 - 1e-12), meta.purity_5s.ge(1 - 1e-12)),
        "Short vs long bout": (meta.bout_duration_s.lt(5), meta.bout_duration_s.ge(10))}
    summary, strata_rows = [], []
    for model, data in frames.items():
        draws = []
        wrong = data.y_pred.to_numpy() != meta.y_true.to_numpy()
        for label, (first, second) in definitions.items():
            child_effects = []
            for subject, indexes in meta.groupby("subject_id").groups.items():
                effects = []
                for true in range(4):
                    ix = np.asarray(indexes)[meta.loc[indexes, "y_true"].eq(true).to_numpy()]
                    i1, i2 = ix[first.iloc[ix]], ix[second.iloc[ix]]
                    if min(len(i1), len(i2)) < 10:
                        continue
                    r1, r2 = wrong[i1].mean(), wrong[i2].mean()
                    effects.append(r1 - r2)
                    strata_rows.append({"model": model, "contrast": label, "subject_id": subject, "true_class": NAMES[true],
                        "first_n": len(i1), "second_n": len(i2), "first_error_rate": r1, "second_error_rate": r2,
                        "difference": r1 - r2})
                if effects:
                    child_effects.append(np.mean(effects))
            draws.append(int(np.isfinite(child_effects).sum()))
            mean, lo, hi = bootstrap(child_effects, rng)
            summary.append({"model": model, "contrast": label, "child_class_standardized_difference": mean,
                "ci_lo": lo, "ci_hi": hi, "eligible_children": len(child_effects),
                "minimum_timestamps_per_child_class_condition": 10,
                "pooled_first_error_rate": wrong[first].mean(), "pooled_second_error_rate": wrong[second].mean(),
                "note": "descriptive paired-child pointwise 95% bootstrap CI; no causal or multiplicity-adjusted inference"})
        if model == REPLAY_AFTER:
            replay_draws(draws, rng)
    return pd.DataFrame(summary), pd.DataFrame(strata_rows)
