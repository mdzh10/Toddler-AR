"""Evaluate the retained primary models and fixed probability-mean comparisons.

Writes only to 140_retained_temporal_evaluation/analysis; no primary prediction is changed.
See REPORTING_SPEC.md. All added probability means are descriptive comparisons.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toddler_ar.sequence_evaluation import run_length_segments, segment_f1_counts, normalized_edit_score

RUN = ROOT / "140_retained_temporal_evaluation"
OUT = RUN / "analysis"
PAPER = Path(os.environ.get("TODDLER_AR_REFERENCE", ROOT.parent / "Plos One Submission"))
PRIMARY = ["LightGBM", "RandomForest", "XGBoost", "HARNet5 pretrained", "HARNet5 scratch", "HARNet5+MS-TCN++", "MonoSelfPAB"]
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
MEAN = "HARNet5 probability mean"
SHORT_MEAN = "HARNet5 short probability mean"
SEED = 20261022


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ci(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return float(x.mean()), float(lo), float(hi)


def canonical_primary_intervals(summary, duration):
    """Reuse published intervals for repeated primary estimands.

    Independent Monte Carlo draws of the same child-bootstrap procedure gave
    slightly different endpoints. Primary estimates remain canonical; intervals
    for new outcomes, controls and paired differences retain their own draws.
    Fail if the underlying point estimates or support no longer agree.
    """
    published = pd.read_csv(PAPER / "data/model_summary.csv").set_index("model")
    published_duration = pd.read_csv(PAPER / "data/duration_class_summary.csv").set_index(["model", "group"])
    changes = []
    for index, row in summary.iterrows():
        if row.model not in published.index:
            continue
        original = published.loc[row.model]
        assert row.children == original.participants == 48
        assert row.timestamps == original.timestamps == 110582
        for metric in ["macro_f1", "accuracy", "segment_f1_50", "edit", "macro_mae_min"]:
            assert np.isclose(row[metric], original[metric], atol=1e-12, rtol=0), (row.model, metric)
            for suffix in ["_lo", "_hi"]:
                column = metric + suffix
                changes.append(dict(model=row.model, group="all", column=column,
                                    previous=float(row[column]), canonical=float(original[column])))
                summary.at[index, column] = original[column]
    fields = {"mae_minutes": "absolute_error_minutes", "bias_minutes": "signed_error_minutes",
              "mae_min_per_hour": "absolute_error_min_per_hour",
              "loa_low": "loa_low_minutes", "loa_high": "loa_high_minutes"}
    for index, row in duration.iterrows():
        if (row.model, row.group) not in published_duration.index:
            continue
        original = published_duration.loc[(row.model, row.group)]
        assert row.children == original.children == 48
        for field, source in fields.items():
            assert np.isclose(row[field], original[source], atol=1e-12, rtol=0), (row.model, row.group, field)
        for prefix, source in [("mae", "absolute_error_minutes"), ("bias", "signed_error_minutes")]:
            for suffix in ["_lo", "_hi"]:
                column = prefix + suffix
                changes.append(dict(model=row.model, group=row.group, column=column,
                                    previous=float(row[column]), canonical=float(original[source + suffix])))
                duration.at[index, column] = original[source + suffix]
    report = dict(reason="Reuse canonical primary child-bootstrap intervals for identical repeated estimands; finite Monte Carlo draws caused the initial discrepancy.",
                  primary_source="data/model_summary.csv", duration_source="data/duration_class_summary.csv",
                  original_point_estimates_and_inferential_families_unchanged=True,
                  control_and_new_endpoint_intervals_unchanged=True,
                  paired_contrast_intervals_unchanged=True, reused_intervals=changes)
    return summary, duration, report


def blocks(frame):
    split = np.flatnonzero((np.diff(frame.center_sample_50hz.to_numpy()) != 25) |
                           (frame.block_id.to_numpy()[1:] != frame.block_id.to_numpy()[:-1])) + 1
    return list(zip(np.r_[0, split].astype(int), np.r_[split, len(frame)].astype(int)))


def metrics(frame, prediction):
    truth = frame.y_true.to_numpy()
    cm = np.bincount(4 * truth + prediction, minlength=16).reshape(4, 4)
    support = cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), support + cm.sum(0), out=np.zeros(4), where=(support + cm.sum(0)) > 0)
    actual = run_length_segments(truth, blocks(frame))
    predicted = run_length_segments(prediction, blocks(frame))
    result = dict(macro_f1=f1[support > 0].mean(), accuracy=float(np.mean(truth == prediction)),
                  macro_mae_min=float(np.abs(support - cm.sum(0)).mean() / 120),
                  reference_bouts=len(actual),predicted_bouts=len(predicted))
    for threshold in (.1, .25, .5):
        tp,fp,fn,f1score=segment_f1_counts(actual, predicted, threshold)
        suffix=str(int(100*threshold))
        result[f"segment_f1_{suffix}"] = f1score
        result[f"segment_precision_{suffix}"] = tp/(tp+fp) if tp+fp else 0
        result[f"segment_recall_{suffix}"] = tp/(tp+fn) if tp+fn else 0
        result[f"segment_tp_{suffix}"],result[f"segment_fp_{suffix}"],result[f"segment_fn_{suffix}"]=tp,fp,fn
    result["edit"] = normalized_edit_score(actual, predicted)
    return result


def smooth_native(native, radius=45):
    native = native.sort_values(["subject_id", "center_sample_50hz"]).reset_index(drop=True)
    results = []
    for _, child in native.groupby("subject_id", sort=False):
        child = child.reset_index(drop=True)
        probabilities = child[[f"prob_{name}" for name in NAMES]].to_numpy(float)
        output = np.empty_like(probabilities)
        for start, stop in blocks(child):
            x = probabilities[start:stop]
            cs = np.vstack([np.zeros((1, 4)), np.cumsum(x, axis=0)])
            indices = np.arange(len(x))
            left, right = np.maximum(indices - radius, 0), np.minimum(indices + radius + 1, len(x))
            output[start:stop] = (cs[right] - cs[left]) / (right - left)[:, None]
        child["y_pred"] = output.argmax(1)
        for k, name in enumerate(NAMES):
            child[f"prob_{name}"] = output[:, k]
        results.append(child)
    return pd.concat(results, ignore_index=True)


def bout_details(frame, prediction, model, participant):
    bounds = blocks(frame)
    truth = frame.y_true.to_numpy()
    actual = run_length_segments(truth, bounds)
    predicted = run_length_segments(prediction, bounds)
    # Block-local matrices avoid any cross-gap association. Scores maximize total
    # IoU, then retain matches >= .1; timing results are conditional on these matches.
    matches, overlap_lists, merged_ids = {}, {}, set()
    for b, (start, stop) in enumerate(bounds):
        ii = [i for i, s in enumerate(actual) if s.block == b]
        jj = [j for j, s in enumerate(predicted) if s.block == b]
        aa, bb = [actual[i] for i in ii], [predicted[j] for j in jj]
        ast = np.array([s.start for s in aa])[:, None]
        aen = np.array([s.stop for s in aa])[:, None]
        bst = np.array([s.start for s in bb])[None, :]
        ben = np.array([s.stop for s in bb])[None, :]
        same = np.array([s.label for s in aa])[:, None] == np.array([s.label for s in bb])[None, :]
        intersection = np.maximum(0, np.minimum(aen, ben) - np.maximum(ast, bst)) * same
        iou = intersection / (np.maximum(aen, ben) - np.minimum(ast, bst))
        for row, col in zip(*linear_sum_assignment(-iou)):
            if iou[row, col] >= .1:
                matches[ii[row]] = (jj[col], float(iou[row, col]))
        for row, i in enumerate(ii):
            overlap_lists[i] = [jj[col] for col in np.flatnonzero(intersection[row] > 0)]
        for col, j in enumerate(jj):
            if np.count_nonzero(intersection[:, col]) >= 2:
                merged_ids.add(j)
    rows = []
    for i, segment in enumerate(actual):
        correct = int(np.count_nonzero(prediction[segment.start:segment.stop] == segment.label))
        length = segment.length * .5
        group = "<2 s" if length < 2 else "2-<5 s" if length < 5 else "5-<10 s" if length < 10 else ">=10 s"
        overlapping = overlap_lists[i]
        matched = matches.get(i)
        onset, offset, overlap = np.nan, np.nan, np.nan
        if matched:
            p = predicted[matched[0]]
            overlap = matched[1]
            if segment.start != bounds[segment.block][0] and p.start != bounds[p.block][0]:
                onset = (p.start - segment.start) * .5
            if segment.stop != bounds[segment.block][1] and p.stop != bounds[p.block][1]:
                offset = (p.stop - segment.stop) * .5
        rows.append(dict(model=model, participant=participant, bout=i, group=NAMES[segment.label],
                         duration_seconds=length, duration_stratum=group, reference_tokens=segment.length,
                         correct_tokens=correct, missed_tokens=segment.length-correct,
                         no_same_class_overlap=not overlapping, less_than_half_correct=correct < segment.length / 2,
                         fragmented=len(overlapping) >= 2, merged=any(j in merged_ids for j in overlapping),
                         matched_iou_10=bool(matched), matched_iou=overlap,
                         onset_error_seconds=onset, offset_error_seconds=offset,
                         edge_censored=segment.start == bounds[segment.block][0] or segment.stop == bounds[segment.block][1]))
    return rows


def duration_rows(frame, prediction, model, participant):
    truth = frame.y_true.to_numpy()
    rows = []
    for k, name in enumerate(NAMES):
        reference = np.count_nonzero(truth == k) / 120
        estimated = np.count_nonzero(prediction == k) / 120
        fp = np.count_nonzero((truth != k) & (prediction == k)) / 120
        fn = np.count_nonzero((truth == k) & (prediction != k)) / 120
        error = estimated - reference
        assert np.isclose(error, fp - fn)
        rows.append(dict(model=model, participant=participant, group=name, reference_minutes=reference,
                         predicted_minutes=estimated, signed_error_minutes=error,
                         absolute_error_minutes=abs(error), false_positive_minutes=fp, false_negative_minutes=fn,
                         gross_mismatch_minutes=fp+fn,
                         cancellation_fraction=1-abs(error)/(fp+fn) if fp+fn else np.nan,
                         evaluated_minutes=len(frame)/120,
                         absolute_error_min_per_hour=abs(error)/len(frame)*7200,
                         relative_error_percent=100*abs(error)/reference if reference >= .5 else np.nan,
                         relative_error_eligible=reference >= .5,
                         reference_absent=reference == 0))
    return rows


def summarize_duration(duration):
    rows = []
    for (model, group), g in duration.groupby(["model", "group"], sort=False):
        mae, low, high = ci(g.absolute_error_minutes)
        bias, bias_low, bias_high = ci(g.signed_error_minutes)
        relative = g.relative_error_percent.dropna()
        rows.append(dict(model=model, group=group, children=len(g), reference_mean_minutes=g.reference_minutes.mean(),
                         mae_minutes=mae, mae_lo=low, mae_hi=high, mae_min_per_hour=g.absolute_error_min_per_hour.mean(),
                         bias_minutes=bias, bias_lo=bias_low, bias_hi=bias_high,
                         loa_low=bias-1.96*g.signed_error_minutes.std(ddof=1),
                         loa_high=bias+1.96*g.signed_error_minutes.std(ddof=1),
                         error_median=g.absolute_error_minutes.median(), error_q25=g.absolute_error_minutes.quantile(.25),
                         error_q75=g.absolute_error_minutes.quantile(.75),error_p90=g.absolute_error_minutes.quantile(.9),
                         error_max=g.absolute_error_minutes.max(),
                         ratio_sum_absolute_error_to_exposure_percent=100*g.absolute_error_minutes.sum()/g.reference_minutes.sum(),
                         relative_eligible_children=len(relative), relative_median_percent=relative.median(),
                         relative_q25_percent=relative.quantile(.25),relative_q75_percent=relative.quantile(.75),
                         reference_absent_children=int(g.reference_absent.sum()),
                         absent_false_positive_mean_minutes=g.loc[g.reference_absent,"false_positive_minutes"].mean(),
                         gross_mismatch_mean_minutes=g.gross_mismatch_minutes.mean(),
                         cancellation_fraction_mean=g.cancellation_fraction.mean()))
    return pd.DataFrame(rows)


def summarize_bouts(bouts):
    rows = []
    for (model, stratum), g in bouts.groupby(["model", "duration_stratum"], sort=False):
        child = g.groupby("participant").agg(bouts=("bout", "size"), tokens=("reference_tokens", "sum"),
                      correct=("correct_tokens", "sum"), missing=("no_same_class_overlap", "mean"),
                      weak=("less_than_half_correct", "mean"), fragmented=("fragmented", "mean"),
                      merged=("merged", "mean"), match=("matched_iou_10", "mean"))
        rows.append(dict(model=model, duration_stratum=stratum, children=len(child), bouts=len(g),
                         reference_minutes=g.reference_tokens.sum()/120,
                         timestamp_recall_child_mean=(child.correct/child.tokens).mean(),
                         missed_bout_fraction_child_mean=child.missing.mean(),
                         weak_bout_fraction_child_mean=child.weak.mean(),
                         fragmented_fraction_child_mean=child.fragmented.mean(),
                         merged_fraction_child_mean=child.merged.mean(),
                         iou10_match_recall_child_mean=child.match.mean(),
                         pooled_missed_bouts=int(g.no_same_class_overlap.sum()),
                         pooled_merged_bouts=int(g.merged.sum()), pooled_fragmented_bouts=int(g.fragmented.sum())))
    return pd.DataFrame(rows)


def summarize_timing(bouts):
    rows = []
    for model, g in bouts.groupby("model", sort=False):
        row = dict(model=model, reference_bouts=len(g), matched_bouts=int(g.matched_iou_10.sum()),
                   match_recall_pooled=g.matched_iou_10.mean(),
                   match_recall_child_mean=g.groupby("participant").matched_iou_10.mean().mean())
        for event in ["onset", "offset"]:
            v = g[f"{event}_error_seconds"].dropna()
            child = g.assign(abs_error=g[f"{event}_error_seconds"].abs()).groupby("participant").abs_error.mean().dropna()
            mean, lo, hi = ci(child)
            row.update({f"{event}_events":len(v), f"{event}_children":len(child),
                        f"{event}_absolute_mean_child_seconds":mean, f"{event}_lo":lo, f"{event}_hi":hi,
                        f"{event}_absolute_median_seconds":v.abs().median(),
                        f"{event}_absolute_q25_seconds":v.abs().quantile(.25),
                        f"{event}_absolute_q75_seconds":v.abs().quantile(.75),
                        f"{event}_signed_mean_seconds":v.mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT/"74_four_class_loso_error_analysis"
    meta = pd.read_parquet(source/"timestamp_context_and_signal.parquet")
    z = np.load(source/"aligned_model_outputs.npz")
    assert np.array_equal(meta.y_true, z["truth"])
    assert np.array_equal(meta.subject_id, z["subject_id"])
    names = z["model_names"].tolist()
    predictions = {name:z["predictions"][:,names.index(name)].astype(int) for name in PRIMARY}
    native_path = ROOT/"61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv"
    native = pd.read_csv(native_path)
    common_keys = ["subject_id", "center_sample_50hz"]
    keys = meta[common_keys+["y_true"]].copy()
    native_on_common = keys.merge(native[common_keys+["y_true","y_pred"]], on=common_keys, validate="one_to_one", suffixes=("", "_native"))
    assert np.array_equal(native_on_common.y_true, native_on_common.y_true_native)
    assert np.array_equal(native_on_common.y_pred, predictions["HARNet5 pretrained"])
    averaged = smooth_native(native)
    averaged.to_csv(OUT/"probability_mean_native_predictions.csv", index=False)
    short_mean = smooth_native(native, radius=2)
    short_mean.to_csv(OUT/"short_probability_mean_native_predictions.csv", index=False)
    controls = [(MEAN, averaged), (SHORT_MEAN, short_mean)]
    for name, frame in controls:
        merged = keys.merge(frame[common_keys+["y_true","y_pred"]], on=common_keys, validate="one_to_one", how="left", suffixes=("", "_control"))
        assert len(merged) == 110582 and merged.y_pred.notna().all()
        assert np.array_equal(merged.y_true, merged.y_true_control)
        predictions[name] = merged.y_pred.to_numpy(int)
    mapping = {s:f"P{i+1:02d}" for i,s in enumerate(sorted(meta.subject_id.unique()))}
    old = pd.read_csv(PAPER/"data/S1_Data_subject_model_metrics.csv").set_index(["model","participant"])
    metric_rows, bout_rows, dur_rows = [], [], []
    for model, pred in predictions.items():
        for subject, indices in meta.groupby("subject_id", sort=False).groups.items():
            ix = np.asarray(indices)
            frame = meta.loc[ix].reset_index(drop=True)
            pp = pred[ix]
            participant = mapping[subject]
            if model in PRIMARY:
                r = old.loc[(model, participant)].to_dict()
                recalculated=metrics(frame,pp)
                for endpoint in ["macro_f1","accuracy","macro_mae_min","segment_f1_10","segment_f1_25","segment_f1_50","edit"]:
                    assert np.isclose(recalculated[endpoint],r[endpoint],atol=1e-12),(model,participant,endpoint)
                r.update(recalculated)
            else:
                r = metrics(frame, pp)
            r.update(model=model,participant=participant,timestamps=len(frame))
            metric_rows.append(r)
            bout_rows.extend(bout_details(frame, pp, model, participant))
            dur_rows.extend(duration_rows(frame, pp, model, participant))
        print(json.dumps({"model":model,"status":"evaluated_48_LOSO_children"}), flush=True)
    pm = pd.DataFrame(metric_rows)
    bouts = pd.DataFrame(bout_rows)
    duration = pd.DataFrame(dur_rows)
    pm.to_csv(OUT/"participant_metrics.csv", index=False)
    bouts.to_csv(OUT/"reference_bout_diagnostics.csv", index=False)
    duration.to_csv(OUT/"duration_child_class_model.csv", index=False)
    summarize_bouts(bouts).to_csv(OUT/"bout_duration_strata.csv", index=False)
    summarize_timing(bouts).to_csv(OUT/"matched_bout_timing.csv", index=False)
    summary = []
    for model, g in pm.groupby("model", sort=False):
        row = dict(model=model,children=len(g),timestamps=int(g.timestamps.sum()))
        for metric in ["macro_f1","accuracy","segment_f1_10","segment_f1_25","segment_f1_50","edit","macro_mae_min",
                       "segment_precision_50","segment_recall_50","reference_bouts","predicted_bouts"]:
            row[metric], row[metric+"_lo"], row[metric+"_hi"] = ci(g[metric])
        summary.append(row)
    summary, duration_summary, interval_report = canonical_primary_intervals(
        pd.DataFrame(summary), summarize_duration(duration))
    summary.to_csv(OUT/"model_summary.csv", index=False)
    duration_summary.to_csv(OUT/"duration_exposure_summary.csv", index=False)
    (OUT/"confidence_interval_reconciliation.json").write_text(json.dumps(interval_report, indent=2))
    # Link short-bout omissions and cancellation to net accumulated-duration error.
    short_rows = []
    for (model, participant), g in bouts.groupby(["model","participant"], sort=False):
        short = g[g.duration_seconds < 5]
        d = duration[(duration.model==model)&(duration.participant==participant)]
        short_rows.append(dict(model=model,participant=participant,short_reference_minutes=short.duration_seconds.sum()/60,
                       short_false_negative_minutes=short.missed_tokens.sum()/120,
                       entirely_missed_short_minutes=short.loc[short.no_same_class_overlap,"duration_seconds"].sum()/60,
                       short_bouts=len(short),short_bouts_merged=int(short.merged.sum()),
                       short_bouts_fragmented=int(short.fragmented.sum()),
                       mean_class_net_absolute_error_minutes=d.absolute_error_minutes.mean(),
                       mean_class_gross_mismatch_minutes=d.gross_mismatch_minutes.mean()))
    pd.DataFrame(short_rows).to_csv(OUT/"short_bout_duration_and_cancellation.csv", index=False)
    contrasts=[]
    full=pm[pm.model=="HARNet5+MS-TCN++"].set_index("participant").sort_index()
    for control in [MEAN,SHORT_MEAN]:
        other=pm[pm.model==control].set_index("participant").sort_index()
        for endpoint in ["macro_f1","segment_f1_50","macro_mae_min"]:
            delta=full[endpoint]-other[endpoint]
            value,low,high=ci(delta)
            contrasts.append(dict(baseline=control,endpoint=endpoint,mean_full_minus_control=value,ci_lo=low,ci_hi=high))
    pd.DataFrame(contrasts).to_csv(OUT/"descriptive_temporal_differences.csv",index=False)
    block_ordinals=np.empty(len(meta),dtype=np.int32)
    for _,indices in meta.groupby("subject_id",sort=False).groups.items():
        ix=np.asarray(indices)
        for ordinal,(start,stop) in enumerate(blocks(meta.loc[ix].reset_index(drop=True))):
            block_ordinals[ix[start:stop]]=ordinal
    np.savez_compressed(OUT/"common_predictions.npz",predictions=np.stack(list(predictions.values()),axis=1),
             model_names=np.array(list(predictions)),truth=meta.y_true.to_numpy(),
             participant=np.array([mapping[s] for s in meta.subject_id]),centers=meta.center_sample_50hz.to_numpy(),
             block_ordinal=block_ordinals)
    manifest={"status":"retained_primary_and_probability_means",
              "all_reported_training":"48 participant-disjoint LOSO refits per learned model",
              "new_additional_seed_repetition":False,"children":48,"timestamps":len(meta),
              "models":list(predictions),"reporting_spec_sha256":sha(RUN/"REPORTING_SPEC.md"),
              "sources":{str(native_path.relative_to(ROOT)):sha(native_path),
                         str((source/"aligned_model_outputs.npz").relative_to(ROOT)):sha(source/"aligned_model_outputs.npz")}}
    (OUT/"analysis_validation.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)


if __name__ == "__main__":
    main()
