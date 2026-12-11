"""Descriptive 23-annotation/4-prediction LOSO analysis; no training or tuning.

Release note: runs on the paper's seven configurations written by script 74; exploratory
models that are not reported were removed, with reported values unchanged (see
error_analysis4.REPLAY_AFTER).
"""
from __future__ import annotations
import ast
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
from toddler_ar import error_analysis4 as e

OUT = ROOT / '80_subject_fine_activity_error_analysis'
SEED = 20261080
MIN_N = 20
FEATURES = ['dynamic_rms_g', 'mean_jerk_g_per_s', 'vector_magnitude_std_g',
            'orientation_variance', 'dominant_frequency_hz', 'spectral_entropy',
            'mean_x_g', 'mean_y_g', 'mean_z_g']


def crosswalk():
    tree = ast.parse((ROOT / 'scripts/57_prepare_four_group_data.py').read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'FINE_TO_GROUP' for t in n.targets))


def load():
    m = pd.read_parquet(e.OUT / 'timestamp_context_and_signal.parquet')
    z = np.load(e.OUT / 'aligned_model_outputs.npz', allow_pickle=False)
    assert len(m) == 110582 and m.subject_id.nunique() == 48
    assert np.array_equal(m.row_id, np.arange(len(m)))
    assert np.array_equal(m.y_true, z['truth'])
    assert np.array_equal(m.center_sample_50hz, z['centers'])
    assert np.array_equal(m.subject_id, z['subject_id'])
    mapping = crosswalk()
    assert np.array_equal(m.fine_label.map(mapping), m.y_true)
    assert set(m.fine_label) == set(range(24)) - {4}
    # Independently delineate fine bouts on the sample-level canonical timeline.
    with h5py.File(e.H5, 'r') as h:
        for child, indexes in m.groupby('subject_id').groups.items():
            g = h['W1'][str(child)]
            fine, valid = g['y_orig'][:].astype(int), g['valid_mask'][:].astype(bool)
            for block, ix in m.loc[indexes].groupby('block_id').groups.items():
                part = m.loc[ix]; start = int(part.block_start_sample.iloc[0]); stop = int(part.block_end_sample.iloc[0])
                f, v = fine[start:stop], valid[start:stop]
                edges = np.r_[start, np.flatnonzero((f[1:] != f[:-1]) | (v[1:] != v[:-1])) + start + 1, stop]
                c = part.center_sample_50hz.to_numpy(dtype=int)
                j = np.searchsorted(edges, c, side='right') - 1
                m.loc[ix, 'fine_bout_start_sample'] = edges[j]
                m.loc[ix, 'fine_bout_end_sample'] = edges[j + 1]
                m.loc[ix, 'fine_bout_duration_s'] = (edges[j + 1] - edges[j]) / 50
                # Distance from actual fine-bout edge; also respects annotation block edges.
                m.loc[ix, 'fine_edge_distance_s'] = np.minimum(c - edges[j], edges[j + 1] - c) / 50
    m['fine_pure_5s'] = m.fine_edge_distance_s.ge(2.5)
    m['fine_bout_key'] = m.block_id + ':' + m.fine_bout_start_sample.astype(int).astype(str)
    return m, z['model_names'].tolist(), z['predictions'], z['probabilities']


def summarize(m, names, pred, probs):
    lookup = e.fine_names(); mapping = crosswalk(); subjects = sorted(m.subject_id.unique())
    fine_ids = sorted(set(range(24)) - {4}); rows = []; groups = []; participant = []
    for mi, model in enumerate(names):
        for child, ix in m.groupby('subject_id').groups.items():
            ix = np.asarray(ix); part = m.loc[ix]; y = part.y_true.to_numpy(); p = pred[ix, mi]
            cm = confusion_matrix(y, p, labels=range(4)); support = cm.sum(1)
            recall = np.divide(cm.diagonal(), support, out=np.full(4, np.nan), where=support > 0)
            supported_fine = []; supported_fine40 = []; fine_scores = []
            for fine in fine_ids:
                a = part[part.fine_label.eq(fine)]; idx = a.index.to_numpy(dtype=int); n = len(a)
                counts = np.bincount(pred[idx, mi], minlength=4); parent = mapping[fine]
                pure = a[a.fine_pure_5s].index.to_numpy(dtype=int)
                value = float(counts[parent] / n) if n else np.nan
                if n >= MIN_N: supported_fine.append(value)
                if n >= 40: supported_fine40.append(value)
                if n: fine_scores.append(value)
                wrong = counts.copy(); wrong[parent] = 0
                r = dict(model=model, subject_id=int(child), fine_label=fine, fine_activity=lookup[fine],
                    parent_id=parent, parent_group=e.NAMES[parent], timestamps=n,
                    grid_equivalent_seconds=n * .5, bouts_with_evaluated_points=a.fine_bout_key.nunique(),
                    supported_n20=n >= 20, supported_n40=n >= 40, correct=int(counts[parent]),
                    group_recall=value, pure_fine_5s_n=len(pure),
                    pure_fine_group_recall=float(np.mean(pred[pure, mi] == parent)) if len(pure) else np.nan,
                    mixed_fine_group_recall=float(np.mean(pred[idx[~a.fine_pure_5s], mi] == parent)) if n > len(pure) else np.nan,
                    dominant_wrong_group=e.NAMES[int(wrong.argmax())] if wrong.sum() else '',
                    wrong_confident_08=int(np.sum((pred[idx, mi] != parent) & (probs[idx, mi].max(1) >= .8))),
                    median_fine_bout_duration_s=a.fine_bout_duration_s.median())
                for k, name in enumerate(e.NAMES):
                    r['count_' + name] = int(counts[k]); r['rate_' + name] = counts[k] / n if n else np.nan
                for d in e.DESCRIPTORS: r['median_' + d] = a[d].median()
                rows.append(r)
            for true in range(4):
                for predicted in range(4):
                    groups.append(dict(model=model, subject_id=int(child), true_id=true, true_group=e.NAMES[true],
                        predicted_id=predicted, predicted_group=e.NAMES[predicted], count=int(cm[true, predicted]),
                        support=int(support[true]), row_rate=cm[true, predicted] / support[true] if support[true] else np.nan))
            wrong = p != y
            participant.append(dict(model=model, subject_id=int(child), timestamps=len(ix), errors=int(wrong.sum()),
                macro_f1=f1_score(y, p, labels=np.unique(y), average='macro', zero_division=0), accuracy=np.mean(~wrong),
                supported_group_balanced_recall=np.nanmean(recall[support >= 20]),
                supported_groups=int(np.sum(support >= 20)),
                equal_fine_recall_n20=np.mean(supported_fine) if supported_fine else np.nan,
                equal_fine_recall_n40=np.mean(supported_fine40) if supported_fine40 else np.nan,
                supported_fine_activities=len(supported_fine), observed_fine_activities=len(fine_scores),
                errors_with_pmax_ge_08=int(np.sum(wrong & (probs[ix, mi].max(1) >= .8))),
                mixed_fine_5s_fraction=np.mean(~part.fine_pure_5s),
                near_group_boundary_fraction=np.mean(part.transition_distance_s.le(1))))
    cells, group_cells, participants = pd.DataFrame(rows), pd.DataFrame(groups), pd.DataFrame(participant)
    # Scores on identical timestamps are paired within child; no new testing/tuning.
    pivot = participants.pivot(index='subject_id', columns='model', values='macro_f1')
    paired = pd.DataFrame({'subject_id': pivot.index, 'harnet5_macro_f1': pivot['HARNet5 pretrained'],
        'mstcn_macro_f1': pivot[e.PRIMARY], 'mstcn_minus_harnet5': pivot[e.PRIMARY] - pivot['HARNet5 pretrained'],
        'cross_model_median_f1': pivot.median(axis=1), 'cross_model_min_f1': pivot.min(axis=1),
        'cross_model_max_f1': pivot.max(axis=1)}).reset_index(drop=True)
    rng = np.random.default_rng(SEED); activity = []; draws = []
    for (model, fine), a in cells.groupby(['model', 'fine_label'], sort=False):
        if draws and model != draws[0]:
            # Replay the draws of the unreported model that followed REPLAY_AFTER.
            for n in draws[1:]:
                rng.integers(0, n, size=(2000, n))
            draws = []
        observed = a[a.timestamps.gt(0)]; eligible = a[a.supported_n20]; values = eligible.group_recall.to_numpy()
        if model == e.REPLAY_AFTER:
            draws = draws or [model]
        if len(values):
            if model == e.REPLAY_AFTER:
                draws.append(len(values))
            q = np.quantile(values, [.1, .25, .5, .75, .9])
            boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1)
            ci = np.quantile(boot, [.025, .975])
        else: q = np.full(5, np.nan); ci = [np.nan, np.nan]
        row = dict(model=model, fine_label=fine, fine_activity=a.fine_activity.iloc[0], parent_group=a.parent_group.iloc[0],
            timestamps=int(a.timestamps.sum()), observed_children=len(observed), eligible_children_n20=len(eligible),
            eligible_children_n40=int(a.supported_n40.sum()), supported_child_mean_recall=values.mean() if len(values) else np.nan,
            supported_child_mean_recall_n40=a[a.supported_n40].group_recall.mean(),
            all_observed_child_mean_recall=observed.group_recall.mean(), pooled_recall=a.correct.sum()/a.timestamps.sum(),
            q10=q[0], q25=q[1], median=q[2], q75=q[3], q90=q[4], iqr=q[3]-q[1],
            pointwise_child_bootstrap_lo=ci[0], pointwise_child_bootstrap_hi=ci[1],
            sparse_for_between_child_claims=len(eligible) < 6,
            pure_supported_child_mean_recall=a[a.pure_fine_5s_n.ge(20)].pure_fine_group_recall.mean(),
            pure_supported_children=int(a.pure_fine_5s_n.ge(20).sum()))
        for k in e.NAMES: row['child_mean_predicted_' + k] = eligible['rate_' + k].mean()
        activity.append(row)
    return cells, group_cells, participants, paired, pd.DataFrame(activity)


def representative(m, ix, confidence):
    ix = np.sort(np.asarray(ix, dtype=int))
    x = m.loc[ix, ['dynamic_rms_g', 'mean_jerk_g_per_s', 'purity_5s', 'fine_bout_duration_s']].to_numpy(float)
    x[:, 3] = np.log1p(x[:, 3]); x = np.c_[x, confidence[ix]]
    med = np.nanmedian(x, axis=0); scale = np.nanquantile(x, .75, axis=0)-np.nanquantile(x, .25, axis=0)
    scale[scale < 1e-8] = 1
    return int(ix[np.argmin(np.nansum(np.abs(x-med)/scale, axis=1))])


def context_match(m, i, ix):
    ix = np.sort(np.asarray(ix, int)); a = m.loc[ix]; r = m.loc[i]
    d = 4*np.abs(a.purity_5s.to_numpy()-r.purity_5s)
    d += 4*np.abs(a.fine_pure_5s.to_numpy(dtype=float)-float(r.fine_pure_5s))
    d += np.abs(np.log1p(a.fine_bout_duration_s)-np.log1p(r.fine_bout_duration_s))
    d += np.abs(np.minimum(a.transition_distance_s,10)-min(r.transition_distance_s,10))/10
    return int(ix[np.argmin(d)])


def select_examples(m, names, pred, probs, cells, activity):
    mi = names.index(e.PRIMARY); raw = names.index('HARNet5 pretrained')
    p = pred[:, mi]; truth = m.y_true.to_numpy(); conf = probs[:, mi].max(1)
    cases = []
    def add(i, j, kind, rule, nc, nd, **extras):
        a, b = m.loc[i], m.loc[j]
        r = dict(case_id=f'case_{len(cases)+1:02d}', kind=kind, focal_model=e.PRIMARY,
            row_id=int(i), control_row_id=int(j), control_match=rule, selection_rule=rule,
            eligible_candidates=int(nc), eligible_controls=int(nd), subject_id=int(a.subject_id),
            control_subject_id=int(b.subject_id), fine_activity=a.fine_activity, control_fine_activity=b.fine_activity,
            true_class=e.NAMES[int(a.y_true)], predicted_class=e.NAMES[int(p[i])],
            control_true_class=e.NAMES[int(b.y_true)], control_predicted_class=e.NAMES[int(p[j])],
            left_correct=bool(p[i] == truth[i]), right_correct=bool(p[j] == truth[j]),
            left_role='Selected error' if p[i] != truth[i] else 'First annotated activity',
            right_role='Correct comparison', fine_label=int(a.fine_label), control_fine_label=int(b.fine_label))
        for prefix, row in [('', a), ('control_', b)]:
            for k in ['block_id', 'center_sample_50hz', 'timestamp_seconds', 'fine_pure_5s', 'purity_5s',
                      'fine_bout_duration_s', 'transition_distance_s', 'fine_edge_distance_s']:
                r[prefix+k] = row[k]
        r.update(extras); cases.append(r)

    a = activity[(activity.model == e.PRIMARY) & (activity.eligible_children_n20 >= 6) & (activity.iqr >= .15)]
    a = a.sort_values(['iqr', 'fine_label'], ascending=[False, True]).head(8)
    for r in a.itertuples():
        c = cells[(cells.model == e.PRIMARY) & (cells.fine_label == r.fine_label) & cells.supported_n20]
        lows = c[c.group_recall <= r.q25].sort_values(['group_recall','subject_id'], ascending=[False,True])
        highs = c[c.group_recall >= r.q75].sort_values(['group_recall','subject_id'])
        selected = None
        for low in lows.itertuples():
            for high in highs.itertuples():
                if low.subject_id == high.subject_id: continue
                left = np.flatnonzero((m.subject_id.eq(low.subject_id) & m.fine_label.eq(r.fine_label)).to_numpy() & (p != truth))
                right = np.flatnonzero((m.subject_id.eq(high.subject_id) & m.fine_label.eq(r.fine_label)).to_numpy() & (p == truth))
                if len(left) and len(right): selected=(left,right,low,high); break
            if selected: break
        if selected is None: continue
        left,right,low,high=selected; pure_left=left[m.loc[left,'fine_pure_5s']]; pure_right=right[m.loc[right,'fine_pure_5s']]
        pure_both=bool(len(pure_left) and len(pure_right))
        if pure_both: left,right=pure_left,pure_right
        i=representative(m,left,conf); j=context_match(m,i,right)
        add(i,j,'Same activity, different children',
            'children nearest activity Q25/Q75 with error/correct support; representative error; context-matched correct comparison; '+
            ('both fine-pure 5s' if pure_both else 'fine-pure restriction relaxed'),len(left),len(right),
            left_child_activity_recall=low.group_recall, right_child_activity_recall=high.group_recall,
            left_child_activity_n=low.timestamps, right_child_activity_n=high.timestamps)

    # Descriptor-based resemblance is a descriptive retrieval measure, not a classifier.
    x=m[FEATURES].to_numpy(float).copy()
    x[:, :3]=np.log1p(np.maximum(x[:, :3],0))
    median=np.nanmedian(x,axis=0); x=np.where(np.isfinite(x),x,median)
    scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0); scale[scale<1e-8]=1
    x=(x-median)/scale
    e.json_write(OUT/'similarity_definition.json',dict(features=FEATURES,transform_first_three='log1p(nonnegative value)',
        imputation_median=median.tolist(),iqr_scale=scale.tolist(),distance='Euclidean / sqrt(number of features)',
        purpose='post-hoc illustrative resemblance only; no labels used to scale features; no predictive evaluation'))
    eligible=m[m.fine_pure_5s].sort_values(['subject_id','block_id','center_sample_50hz'])
    # Remove overlapping 5s donor windows greedily within each annotation block.
    independent=[]
    for _, g in eligible.groupby(['subject_id','block_id'],sort=True):
        last=-10**15
        for r in g.itertuples():
            if r.center_sample_50hz-last>=250: independent.append(r.Index); last=r.center_sample_50hz
    independent=np.asarray(independent,int)
    for true,wrong in [(0,1),(1,2),(2,3),(3,2)]:
        left=independent[(truth[independent]==true)&(p[independent]==wrong)]
        right=independent[(truth[independent]==wrong)&(p[independent]==wrong)]
        if not len(left) or not len(right):continue
        i=representative(m,left,conf)
        right=right[(m.loc[right,'subject_id'].to_numpy()!=m.loc[i,'subject_id']) &
                    (m.loc[right,'fine_label'].to_numpy()!=m.loc[i,'fine_label'])]
        if not len(right):continue
        nn=NearestNeighbors(n_neighbors=1).fit(x[right]); distance,ix=nn.kneighbors(x[[i]])
        j=int(right[int(ix[0,0])]); d=float(distance[0,0]/np.sqrt(len(FEATURES)))
        all_d=np.linalg.norm(x[right]-x[i],axis=1)/np.sqrt(len(FEATURES))
        add(i,j,'Similar descriptors, different annotated groups',
            'fine-pure nonoverlapping windows; representative directed error; nearest descriptive signal profile in a different child correctly predicted as the error group',
            len(left),len(right),standardized_feature_distance=d,median_eligible_donor_distance=float(np.median(all_d)))
    for f1,f2 in [(3,2),(21,19)]:
        left=independent[(m.loc[independent,'fine_label'].to_numpy()==f1)&(p[independent]==truth[independent])]
        right=independent[(m.loc[independent,'fine_label'].to_numpy()==f2)&(p[independent]==truth[independent])]
        if not len(left) or not len(right):continue
        i=representative(m,left,conf); right=right[m.loc[right,'subject_id'].to_numpy()!=m.loc[i,'subject_id']]
        if not len(right):continue
        j=context_match(m,i,right)
        add(i,j,'Different activities sharing a four-class group',
            'both four-class correct; different fine annotations and children; representative first activity, context-matched second',len(left),len(right))
    candidates=np.flatnonzero((p!=truth)&(pred[:,raw]==truth))
    for _ in range(2):
        if not len(candidates):break
        i=representative(m,candidates,conf)
        right=np.flatnonzero(m.fine_label.eq(m.loc[i,'fine_label']).to_numpy() & (p==truth)&m.subject_id.ne(m.loc[i,'subject_id']).to_numpy())
        if not len(right):break
        j=context_match(m,i,right)
        add(i,j,'Temporal model error despite correct HARNet5',
            'same held-out timestamp: HARNet5 correct, MS-TCN++ wrong; same-fine different-child correct comparison matched on context',len(candidates),len(right))
        candidates=candidates[m.loc[candidates,'subject_id'].to_numpy()!=m.loc[i,'subject_id']]
    # Additional exploratory subject examples, explicitly selected from observed scores.
    child_scores=[]
    for child, ix in m.groupby('subject_id').groups.items():
        ix=np.asarray(ix); y=truth[ix]
        scores=[f1_score(y,pred[ix,k],labels=np.unique(y),average='macro',zero_division=0) for k in range(len(names))]
        child_scores.append((int(child),float(np.median(scores)),scores[mi]-scores[raw]))
    targets=[(min(child_scores,key=lambda t:(t[1],t[0]))[0],'Persistently difficult held-out recording'),
             (min(child_scores,key=lambda t:(t[2],t[0]))[0],'Largest child-level temporal-model decrease')]
    for child,kind in targets:
        left=np.flatnonzero(m.subject_id.eq(child).to_numpy()&(p!=truth))
        pure=left[m.loc[left,'fine_pure_5s']]
        if len(pure):left=pure
        if not len(left):continue
        i=representative(m,left,conf)
        right=np.flatnonzero(m.subject_id.ne(child).to_numpy()&m.fine_label.eq(m.loc[i,'fine_label']).to_numpy()&(p==truth))
        if not len(right):continue
        j=context_match(m,i,right)
        add(i,j,kind,'exploratory selection by child median F1 across locally fitted models or MS-TCN minus HARNet5 F1; representative error; same-fine different-child context-matched correct comparison',len(left),len(right))
    return pd.DataFrame(cases)


def save_windows(m,cases):
    ids=sorted(set(cases.row_id.astype(int))|set(cases.control_row_id.astype(int)))
    windows=[]
    with h5py.File(e.H5,'r') as h:
        for i in ids:
            r=m.loc[i]; c=int(r.center_sample_50hz)
            windows.append(h['W1'][str(int(r.subject_id))]['X_raw'][c-125:c+125])
    np.savez_compressed(OUT/'selected_central_windows.npz',row_ids=np.asarray(ids),xyz=np.stack(windows),sampling_hz=np.array(50))
    descriptors=m.loc[ids,['row_id','subject_id','fine_label','y_true']+FEATURES+['mean_enmo_g','fine_bout_duration_s','fine_pure_5s']]
    descriptors.to_csv(OUT/'selected_window_descriptors.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True)
    paths=[e.OUT/'timestamp_context_and_signal.parquet',e.OUT/'aligned_model_outputs.npz',e.OUT/'prediction_sources.json',e.H5,
        ROOT/'configs/labels.yaml',ROOT/'scripts/57_prepare_four_group_data.py',
        ROOT/'paper1_plan/EXPERIMENT80_SUBJECT_FINE_ACTIVITY_ERRORS.md']
    e.json_write(OUT/'input_manifest.json',{str(p.relative_to(ROOT)):e.sha256(p) for p in paths})
    m,names,p,prob=load(); print('Loaded canonical support and fine bouts',flush=True)
    cells,groups,participants,paired,activity=summarize(m,names,p,prob)
    for file,frame in [('subject_activity_metrics.csv',cells),('subject_group_confusions.csv',groups),
        ('subject_metrics.csv',participants),('paired_subject_model_comparison.csv',paired),('activity_summary.csv',activity)]:
        frame.to_csv(OUT/file,index=False)
    cases=select_examples(m,names,p,prob,cells,activity); cases.to_csv(OUT/'examples.csv',index=False)
    m[['row_id','subject_id','fine_label','y_true','fine_bout_start_sample','fine_bout_end_sample',
       'fine_bout_duration_s','fine_edge_distance_s','fine_pure_5s','fine_bout_key']].to_parquet(OUT/'fine_context.parquet',index=False)
    save_windows(m,cases)
    primary=participants[participants.model.eq(e.PRIMARY)]; delta=paired.mstcn_minus_harnet5
    summary=dict(status='analysis_complete_pending_validation',children=48,timestamps=len(m),fine_activities=23,models=len(names),
        primary_model=e.PRIMARY,primary_child_macro_f1_mean=primary.macro_f1.mean(),
        primary_child_macro_f1_quantiles=primary.macro_f1.quantile([0,.25,.5,.75,1]).to_dict(),
        children_mstcn_improves=int((delta>1e-12).sum()),children_mstcn_worsens=int((delta < -1e-12).sum()),
        children_tied=int((abs(delta)<=1e-12).sum()),examples=len(cases),example_types=cases.kind.value_counts().to_dict(),
        minimum_cell_timestamps=20,sensitivity_minimum=40,bootstrap_replicates=2000,bootstrap_seed=SEED,
        fine_recognition_definition='correct prediction of four-class parent conditional on fine annotation; not 23-class classification',
        inference='descriptive child summaries and pointwise child-bootstrap intervals; no causal or timestamp independence claims',
        training_or_tuning=False,transition_fitting=False,completed_utc=datetime.now(timezone.utc).isoformat())
    e.json_write(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
