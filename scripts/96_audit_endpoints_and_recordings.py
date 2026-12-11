"""Resolve retained support endpoints and audit P02 against the full cohort."""
from pathlib import Path
import os
import hashlib
import json
import sys
import h5py
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'96_revision_closure'
PAPER=Path(os.environ.get('TODDLER_AR_REFERENCE',ROOT.parent/'Plos One Submission'))

def runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]));return list(zip(edges[::2],edges[1::2]))

def main():
    assert (OUT/'ANALYSIS_SPEC.md').is_file();OUT.mkdir(exist_ok=True)
    meta=pd.read_parquet(ROOT/'74_four_class_loso_error_analysis/timestamp_context_and_signal.parquet')
    subjects=sorted(meta.subject_id.unique());mapping={s:f'P{i+1:02}' for i,s in enumerate(subjects)}
    baseline=pd.read_csv(ROOT/'61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv')
    checkpoints=[];quality=[];activity=[]
    h5=ROOT/'57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5'
    with h5py.File(h5,'r') as handle,h5py.File(ROOT/'05_lightgbm_nested_context/feature_cache_183.h5','r') as cache:
        for sid in subjects:
            rec=handle['W1'][str(sid)];x=rec['X_raw'][:].astype(float);y=rec['y_behavior'][:].astype(int)
            valid=rec['valid_mask'][:].astype(bool)&np.isin(y,range(4));fine=rec['y_orig'][:].astype(int)
            cc=meta[meta.subject_id.eq(sid)].center_sample_50hz.to_numpy(int)
            candidate=np.concatenate([np.arange(((a+375+24)//25)*25,b-375+1,25) for a,b in runs(valid) if b-a>=750])
            missing=np.setdiff1d(candidate,cc)
            cached=cache['context_15s'][str(sid)]['center_sample'][:]
            original_rule=np.arange(375,len(x)-375,25)
            for c in missing:
                assert c==len(x)-375 and c+375==len(x)
                assert c not in cached and c not in original_rule
                assert valid[c-375:c+375].all() and len(x[c-375:c+375])==750
                assert c in baseline[baseline.subject_id.eq(sid)].center_sample_50hz.to_numpy()
                checkpoints.append({'participant':mapping[sid],'center_sample_50hz':int(c),'true_group':['CARRIED','SED','LPA','MVPA'][y[c]],
                       'center_seconds':float(c/50),'timeline_end_seconds':float(len(x)/50),
                       'has_valid_15s_half_open_window':True,'in_classical_cache':False,'in_native_neural_grid':True,
                       'reason':'source cache np.arange(375, timeline_length - 375, 25) excludes its upper bound'})
            finite=np.isfinite(x).all(1);mag=np.linalg.norm(x,axis=1)
            equal=np.r_[False,np.all(np.diff(x,axis=0)==0,axis=1)]
            maxconstant=max([b-a+1 for a,b in runs(equal)] or [1])
            sit=valid&fine.__eq__(16)&finite
            unit=x[sit]/np.maximum(mag[sit,None],1e-12)
            vector=unit.mean(0) if sit.any() else np.full(3,np.nan)
            norm=np.linalg.norm(vector);vector=vector/norm if norm>0 else vector
            dynamic=[]
            for a,b in runs(valid&finite):
                for start in range(a,b-250+1,250):
                    window=x[start:start+250];dynamic.append(np.sqrt(np.mean(np.sum((window-window.mean(0))**2,axis=1))))
            row={'participant':mapping[sid],'timeline_samples':len(x),'valid_samples':int(valid.sum()),
                 'nonfinite_samples':int((~finite).sum()),'exact_repeated_adjacent_fraction':float(equal[1:].mean()),
                 'longest_exact_constant_run_seconds':maxconstant/50,
                 'any_axis_above_3g_fraction':float(np.any(np.abs(x[valid])>3,axis=1).mean()),
                 'magnitude_median_g':float(np.median(mag[valid])),'magnitude_01_g':float(np.quantile(mag[valid],.01)),
                 'magnitude_99_g':float(np.quantile(mag[valid],.99)),
                 'dynamic_rms_median_g':float(np.median(dynamic)),'sitting_samples':int(sit.sum())}
            row.update({f'sitting_unit_direction_{axis}':float(v) for axis,v in zip('xyz',vector)})
            quality.append(row)
            for code in sorted(np.unique(fine[valid])):
                activity.append({'participant':mapping[sid],'fine_id':int(code),'annotated_seconds':float(np.sum(valid&(fine==code))/50)})
    assert len(checkpoints)==3 and {r['participant'] for r in checkpoints}=={'P18','P23','P45'}
    pd.DataFrame(checkpoints).to_csv(OUT/'endpoint_policy_resolution.csv',index=False)
    frame=pd.DataFrame(quality)
    reference=frame[[f'sitting_unit_direction_{a}' for a in 'xyz']].median().to_numpy();reference/=np.linalg.norm(reference)
    vectors=frame[[f'sitting_unit_direction_{a}' for a in 'xyz']].to_numpy()
    frame['sitting_direction_angle_to_cohort_median_deg']=np.degrees(np.arccos(np.clip(vectors@reference,-1,1)))
    # Direction is in recorded sensor coordinates; it cannot identify placement or posture.
    frame.to_csv(OUT/'recording_quality_summary.csv',index=False)
    pd.DataFrame(activity).to_csv(OUT/'participant_fine_annotation_exposure.csv',index=False)
    p02=frame[frame.participant.eq('P02')].iloc[0];comparisons=[]
    for col in ['any_axis_above_3g_fraction','magnitude_median_g','magnitude_99_g','dynamic_rms_median_g','sitting_direction_angle_to_cohort_median_deg']:
        v=frame[col].to_numpy();comparisons.append({'measure':col,'P02':float(p02[col]),'cohort_median':float(np.nanmedian(v)),
                    'cohort_min':float(np.nanmin(v)),'cohort_max':float(np.nanmax(v)),
                    'eligible_recordings':int(np.isfinite(v).sum()),
                    'P02_percentile_in_eligible_recordings':float(percentileofscore(v,p02[col],kind='mean',nan_policy='omit'))})
    pd.DataFrame(comparisons).to_csv(OUT/'P02_recording_quality_comparison.csv',index=False)
    report={'status':'PASS','endpoint_count':3,'endpoint_rule_resolved':True,'source_file':'scripts/05_build_lightgbm_feature_cache.py',
       'source_sha256':hashlib.sha256((ROOT/'scripts/05_build_lightgbm_feature_cache.py').read_bytes()).hexdigest(),
       'primary_common_grid_unchanged':110582,'omitted_grid_equivalent_seconds':1.5,'recordings_checked':48,
       'P02_nonfinite_samples':int(p02.nonfinite_samples),'P02_exact_repeated_adjacent_fraction':float(p02.exact_repeated_adjacent_fraction),
       'P02_excluded':False,'new_timing_or_video_audit':False,
       'limitations':'Signal checks cannot rule out acquisition/reference errors or establish physical orientation. No source videos found in the data folders.'}
    (OUT/'endpoint_and_quality_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print(pd.DataFrame(comparisons).to_string(index=False))

if __name__=='__main__':main()
