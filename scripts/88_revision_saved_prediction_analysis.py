"""Reviewer-requested duration, coverage and metric checks; no fitting or decoding."""
from pathlib import Path
import os
import hashlib
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import h5py
from sklearn.metrics import f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '88_revision_validation'
PAPER = Path(os.environ.get('TODDLER_AR_REFERENCE', ROOT.parent / 'Plos One Submission'))
NAMES = ['CARRIED', 'SED', 'LPA', 'MVPA']
CENTRAL = ['HARNet5 pretrained', 'HARNet5+MS-TCN++', 'HARNet5 scratch']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')

def runs(mask):
    edges = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1])+1, len(mask)]
    return [(int(a),int(b)) for a,b in zip(edges[:-1],edges[1:]) if mask[a]]

def main():
    OUT.mkdir(exist_ok=True)
    spec = '''# Revision analyses specified before calculation, 20 October 2026
Descriptive analyses of retained four-class LOSO predictions; no new decoding or fitting.
All 11 models: 48 children, identical 110,582 centers. Four-class signed duration
bias, MAE, SD and conventional bias +/- 1.96 SD limits of agreement, percentile
child bootstrap intervals (10,000 resamples; seed 20261020), minutes per evaluated
hour for every class. Relative errors undefined for zero reference duration.
Pooled fixed-four-class F1 complements equal-child present-class F1; absent-class
false positives reported explicitly. Coverage uses native sample counts and the
union of centered half-second cells, with half-sample edge weights. Native neural
support is reported separately. No equivalence test or application threshold is
chosen. Limits of agreement are descriptive and checked visually for changing
spread. No synchronization offset estimation or lag sensitivity is performed,
following the author's instruction to use a brief supplied synchronization summary.
Inspect retained raw signals for nonfinite samples, flatlining, clipping and
within-recording orientation patterns; these checks cannot identify a fault by
themselves. Extract local annotation manual/protocol text for reporting evidence.
'''
    path = OUT / 'ANALYSIS_SPEC.md'
    if not path.exists(): path.write_text(spec, encoding='utf-8')
    save('analysis_spec_record.json', {'sha256':sha(path),'timing':'written before calculations','synchronization_work':'not pursued; author summary pending'})
    source = ROOT / '74_four_class_loso_error_analysis'
    manifest = json.loads((source/'prediction_sources.json').read_text())
    for item in manifest.values():
        assert sha(ROOT / item['path']) == item['sha256']
    meta = pd.read_parquet(source/'timestamp_context_and_signal.parquet')
    z = np.load(source/'aligned_model_outputs.npz')
    names = z['model_names'].tolist(); truth = z['truth']; predictions = z['predictions']
    assert len(meta)==110582 and meta.subject_id.nunique()==48 and np.array_equal(truth,meta.y_true)
    subjects = sorted(meta.subject_id.unique())
    mapping = {s:f'P{i+1:02d}' for i,s in enumerate(subjects)}
    rng = np.random.default_rng(20261020)
    boot = rng.integers(0,48,size=(10000,48))
    records=[]; pooled=[]; absent=[]
    for k,model in enumerate(names):
        pred = predictions[:,k].astype(int)
        pooled.append({'model':model,'timestamps':len(truth),'accuracy':float(np.mean(pred==truth)),
                       'macro_f1_fixed_four_classes':f1_score(truth,pred,labels=list(range(4)),average='macro',zero_division=0)})
        np.savetxt(OUT/f'pooled_confusion_{k:02d}.csv',confusion_matrix(truth,pred,labels=list(range(4))),delimiter=',',fmt='%d',header=','.join(NAMES))
        for subject,group in meta.groupby('subject_id',sort=True):
            ix=group.index.to_numpy(); t=truth[ix]; p=pred[ix]; exposure=len(ix)*.5/60
            for c,label in enumerate(NAMES):
                ref=(t==c).sum()*.5/60; est=(p==c).sum()*.5/60; error=est-ref
                row=dict(model=model,participant=mapping[subject],group=label,timestamps=len(ix),evaluated_minutes=exposure,
                         reference_minutes=ref,predicted_minutes=est,signed_error_minutes=error,absolute_error_minutes=abs(error),
                         signed_error_min_per_hour=error/exposure*60,absolute_error_min_per_hour=abs(error)/exposure*60,
                         relative_error_percent=error/ref*100 if ref>0 else np.nan,reference_present=bool(ref>0))
                records.append(row)
                if ref==0: absent.append(row)
    duration=pd.DataFrame(records); duration.to_csv(OUT/'duration_child_class_model.csv',index=False)
    pd.DataFrame(pooled).to_csv(OUT/'pooled_four_class_metrics.csv',index=False)
    pd.DataFrame(absent).to_csv(OUT/'absent_class_false_positive_time.csv',index=False)
    summary=[]
    for (model,label),g in duration.groupby(['model','group'],sort=False):
        g=g.sort_values('participant'); assert len(g)==48
        row={'model':model,'group':label,'children':48,'reference_present_children':int(g.reference_present.sum())}
        for col in ['signed_error_minutes','absolute_error_minutes','signed_error_min_per_hour','absolute_error_min_per_hour']:
            a=g[col].to_numpy(); ci=np.quantile(a[boot].mean(1),[.025,.975]); row[col]=a.mean();row[col+'_lo']=ci[0];row[col+'_hi']=ci[1]
        e=g.signed_error_minutes.to_numpy(); sd=e.std(ddof=1)
        row.update(error_sd_minutes=sd,loa_low_minutes=e.mean()-1.96*sd,loa_high_minutes=e.mean()+1.96*sd,
                   absolute_error_median_minutes=float(np.median(abs(e))),absolute_error_max_minutes=float(max(abs(e))),
                   reference_mean_minutes=g.reference_minutes.mean(),predicted_mean_minutes=g.predicted_minutes.mean())
        summary.append(row)
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'duration_class_summary.csv',index=False)
    old=pd.read_csv(PAPER/'data/S1_Data_subject_model_metrics.csv')
    for model,g in duration.groupby('model'):
        bychild=g.groupby('participant').absolute_error_minutes.mean()
        expected=old[old.model.eq(model)].set_index('participant').macro_mae_min
        assert np.allclose(bychild.loc[expected.index],expected,atol=1e-12),model

    native_path=ROOT/'61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv'
    native=pd.read_csv(native_path)
    coverage=[]; classcoverage=[]; quality=[]; native_metrics=[]
    h5=ROOT/'57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5'
    with h5py.File(h5,'r') as handle:
        for subject,local in meta.groupby('subject_id',sort=True):
            rec=handle['W1'][str(subject)]; y=rec['y_behavior'][:].astype(int); valid=rec['valid_mask'][:].astype(bool)&np.isin(y,range(4))
            centers=local.center_sample_50hz.to_numpy(int); assert np.array_equal(y[centers],local.y_true)
            represented=np.zeros(len(y),float)
            breaks=np.r_[0,np.flatnonzero(np.diff(centers)!=25)+1,len(centers)]
            for a,b in zip(breaks[:-1],breaks[1:]):
                lo,hi=int(centers[a]-13),int(centers[b-1]+13)
                assert lo>=0 and hi<=len(y) and valid[lo:hi].all()
                represented[lo:hi]=1; represented[lo]=represented[hi-1]=.5
            assert np.isclose(represented.sum(),len(centers)*25)
            nativecenters=native[native.subject_id.eq(subject)].center_sample_50hz.to_numpy(int)
            assert np.isin(centers,nativecenters).all()
            eligible5=np.zeros(len(y),bool); eligible15=np.zeros(len(y),bool)
            for a,b in runs(valid):
                if b-a>=250:eligible5[a+125:b-125+1]=True
                if b-a>=750:eligible15[a+375:b-375+1]=True
            grid=np.arange(0,len(y),25); grid=grid[valid[grid]]; omitted=np.setdiff1d(grid,centers)
            coverage.append(dict(participant=mapping[subject],timeline_seconds=len(y)/50,valid_seconds=valid.sum()/50,
                                 represented_seconds=represented.sum()/50,represented_fraction=represented.sum()/valid.sum(),
                                 common_centers=len(centers),native_deep_centers=len(nativecenters),
                                 omitted_global_valid_centers=len(omitted),omitted_without_5s_context=int((~eligible5[omitted]).sum()),
                                 omitted_with_5s_without_15s_context=int((eligible5[omitted]&~eligible15[omitted]).sum()),
                                 omitted_with_15s_context=int(eligible15[omitted].sum())))
            for c,label in enumerate(NAMES):
                mask=valid&(y==c); den=mask.sum()
                classcoverage.append(dict(participant=mapping[subject],group=label,native_valid_seconds=den/50,
                                          represented_seconds=represented[mask].sum()/50,grid_label_seconds=int((y[centers]==c).sum())*.5,
                                          represented_fraction=represented[mask].sum()/den if den else np.nan))
            xyz=rec['X_raw'][:].astype(float); magnitude=np.linalg.norm(xyz,axis=1)
            sitting=(rec['y_orig'][:]==3)&valid
            quality.append(dict(participant=mapping[subject],nonfinite_samples=int((~np.isfinite(xyz)).any(1).sum()),
                                repeated_adjacent_xyz_fraction=float(np.all(np.diff(xyz,axis=0)==0,axis=1).mean()),
                                any_axis_over_3g_fraction=float((abs(xyz)>3).any(1).mean()),magnitude_median_g=float(np.median(magnitude)),
                                magnitude_99th_g=float(np.quantile(magnitude,.99))))
    cov=pd.DataFrame(coverage); cov.to_csv(OUT/'coverage_by_child.csv',index=False)
    cc=pd.DataFrame(classcoverage); cc.to_csv(OUT/'coverage_by_child_class.csv',index=False)
    pd.DataFrame(quality).to_csv(OUT/'signal_quality_by_child.csv',index=False)
    for model,relative in [('HARNet5 pretrained','61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv'),
                           ('HARNet5+MS-TCN++','62_harnet5_mstcnpp_four_class_loso/harnet5_mstcnpp_loso_oof_predictions.csv'),
                           ('HARNet5 scratch','68_harnet5_scratch_four_class_loso/harnet5_scratch_loso_oof_predictions.csv')]:
        frame=pd.read_csv(ROOT/relative)
        for subject,g in frame.groupby('subject_id'):
            native_metrics.append(dict(model=model,participant=mapping[subject],timestamps=len(g),
                                       macro_f1_present=f1_score(g.y_true,g.y_pred,labels=np.unique(g.y_true),average='macro',zero_division=0),
                                       duration_mae_minutes=float(np.mean([abs((g.y_pred==c).sum()-(g.y_true==c).sum())*.5/60 for c in range(4)]))))
    pd.DataFrame(native_metrics).to_csv(OUT/'native_support_central_model_metrics.csv',index=False)
    docs=[]
    for path in (ROOT.parent.parent/'Data/Annotation').glob('*.docx'):
        with zipfile.ZipFile(path) as archive:
            tree=ET.fromstring(archive.read('word/document.xml'))
            paragraphs=[''.join(p.itertext()) for p in tree.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')]
            # Extract w:t only to avoid repeated XML text/field instructions.
            paragraphs=[''.join(t.text or '' for t in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')) for p in tree.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')]
        target=OUT/(path.stem+'_internal.txt');target.write_text('\n'.join(paragraphs),encoding='utf-8')
        docs.append({'source':str(path),'sha256':sha(path),'text':target.name})
    save('local_document_inventory_internal.json',docs)
    fig,axes=plt.subplots(2,2,figsize=(9,7.2))
    for ax,label in zip(axes.flat,NAMES):
        g=duration[duration.model.eq('HARNet5+MS-TCN++')&duration.group.eq(label)]
        row=summary[summary.model.eq('HARNet5+MS-TCN++')&summary.group.eq(label)].iloc[0]
        ax.scatter((g.reference_minutes+g.predicted_minutes)/2,g.signed_error_minutes,s=22,alpha=.8,color='#3977b6')
        ax.axhline(0,color='.6',lw=.6)
        ax.axhline(row.signed_error_minutes,color='black',lw=1,label='Mean bias')
        ax.axhline(row.loa_low_minutes,color='#b25c3b',ls='--',lw=1,label='Bias +/- 1.96 SD')
        ax.axhline(row.loa_high_minutes,color='#b25c3b',ls='--',lw=1)
        ax.set_title(label);ax.set_xlabel('Mean reference and predicted duration (min)');ax.set_ylabel('Predicted minus reference (min)')
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'duration_agreement.pdf',bbox_inches='tight');fig.savefig(OUT/'duration_agreement.png',dpi=180,bbox_inches='tight')
    from PIL import Image
    fig.savefig(OUT/'duration_agreement.tif',dpi=400,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    result={'status':'PASS','children':48,'common_timestamps':len(meta),'models':names,'duration_rows':len(duration),
            'duration_identity_check':'reproduces all retained per-child per-class averaged MAEs',
            'bootstrap_replicates':10000,'bootstrap_seed':20261020,'new_model_fitting':False,'decoding':False,
            'valid_annotated_seconds':cov.valid_seconds.sum(),'common_represented_seconds':cov.represented_seconds.sum(),
            'coverage_of_valid_seconds':cov.represented_seconds.sum()/cov.valid_seconds.sum(),
            'minimum_child_coverage':cov.represented_fraction.min(),'synchronization':'no detailed timing audit; author summary pending',
            'inputs':{str((source/'aligned_model_outputs.npz').relative_to(ROOT)):sha(source/'aligned_model_outputs.npz'),
                      str((source/'timestamp_context_and_signal.parquet').relative_to(ROOT)):sha(source/'timestamp_context_and_signal.parquet')}}
    save('validation.json',result)
    print(json.dumps(result,indent=2))
    print(summary[summary.model.eq('HARNet5+MS-TCN++')][['group','signed_error_minutes','absolute_error_minutes','absolute_error_min_per_hour']].to_string(index=False))

if __name__=='__main__':main()
