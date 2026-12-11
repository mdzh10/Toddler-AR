"""Validate completed rate runs and reproduce the paper's original metric definitions."""
from pathlib import Path
import os
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from toddler_ar.sequence_evaluation import contiguous_blocks,run_length_segments,segment_f1_counts,normalized_edit_score
PAPER=Path(os.environ.get('TODDLER_AR_REFERENCE',ROOT.parent/'Plos One Submission'));OUT=ROOT/'96_revision_closure/rate_sensitivity'
KEYS=['subject_id','center_sample_50hz'];NAMES=['CARRIED','SED','LPA','MVPA']
METRICS=['macro_f1','accuracy','segment_f1_50','edit','macro_mae_min','mvpa_abs_err_min_per_h']
BASE={
 'pretrained_finetune':('61_harnet5_four_class_loso','harnet5_loso_oof_predictions.csv','HARNet5 pretrained'),
 'scratch':('68_harnet5_scratch_four_class_loso','harnet5_scratch_loso_oof_predictions.csv','HARNet5 scratch'),
 'mstcnpp':('62_harnet5_mstcnpp_four_class_loso','harnet5_mstcnpp_loso_oof_predictions.csv','HARNet5+MS-TCN++')}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def metrics(frame):
    t=frame.y_true.to_numpy(int);p=frame.y_pred.to_numpy(int)
    cm=confusion_matrix(t,p,labels=range(4));support=cm.sum(1)
    f1=np.divide(2*cm.diagonal(),cm.sum(1)+cm.sum(0),out=np.zeros(4),where=cm.sum(1)+cm.sum(0)>0)
    blocks=contiguous_blocks(frame.center_sample_50hz.to_numpy()/50,.5)
    ts=run_length_segments(t,blocks);ps=run_length_segments(p,blocks)
    errors=(np.bincount(p,minlength=4)-np.bincount(t,minlength=4))*.5/60
    return {'macro_f1':float(f1[support>0].mean()),'accuracy':float(np.mean(t==p)),
            'segment_f1_50':segment_f1_counts(ts,ps,.5)[3],'edit':normalized_edit_score(ts,ps),
            'macro_mae_min':float(np.abs(errors).mean()),'mvpa_abs_err_min_per_h':abs(errors[3])/(len(t)*.5/3600)}

def validate_run(root,arm,reference,seed,hz):
    checkpoint='mstcnpp_final.pt' if arm=='mstcnpp' else 'HARNet5_final.pt'
    folders=sorted((root/'children').glob('child_*'));assert len(folders)==48,(root,len(folders))
    cfg=yaml.safe_load((root/'config_snapshot.yaml').read_text())
    assert cfg['training']['seed']==(20260830+seed-20260812 if arm=='mstcnpp' else seed)
    if arm!='mstcnpp':assert cfg['data']['model_sampling_hz']==hz
    audits=[]
    for folder in folders:
        assert (folder/'_COMPLETE').is_file()
        child=int(folder.name.removeprefix('child_'))
        info=json.loads((folder/'child_summary.json').read_text())
        stored_hash=info.get('final_checkpoint_sha256')
        if stored_hash is None:
            stored_hash=json.loads((folder/'refit_summary.json').read_text())['final_checkpoint_sha256']
        assert sha(folder/checkpoint)==stored_hash,folder
        if arm=='mstcnpp':assert info['development_children']==47 and info['test_opened_after_checkpoint']
        else:
            refit=json.loads((folder/'refit_summary.json').read_text())
            assert refit['development_children']==47 and not refit['held_out_child_loaded']
            assert refit['model']['arm']==arm
            if arm=='scratch':assert refit['model']['pretrained_feature_tensors_loaded']==0
        audits.append({'arm':arm,'hz':hz,'seed':seed,'child':child,'final_checkpoint_sha256':stored_hash})
    return audits

def main():
    OUT.mkdir(parents=True,exist_ok=True);assert (OUT.parent/'ANALYSIS_SPEC.md').is_file()
    native=pd.read_csv(ROOT/BASE['pretrained_finetune'][0]/BASE['pretrained_finetune'][1]).sort_values(KEYS).reset_index(drop=True)
    meta=pd.read_parquet(ROOT/'74_four_class_loso_error_analysis/timestamp_context_and_signal.parquet').sort_values(KEYS).reset_index(drop=True)
    assert len(native)==112583 and len(meta)==110582
    participants={s:f'P{i+1:02}' for i,s in enumerate(sorted(meta.subject_id.unique()))}
    rows=[];sources=[];audits=[]
    for hz in [50,30]:
        for arm,(base,filename,label) in BASE.items():
            root=ROOT/base if hz==50 else ROOT/f'89_harnet_rate_loso/30hz_seed_20260812/{arm}'
            path=root/filename
            if hz==30 and arm=='scratch':path=root/'harnet5_loso_oof_predictions.csv'
            frame=pd.read_csv(path).sort_values(KEYS).reset_index(drop=True)
            assert len(frame)==112583 and not frame.duplicated(KEYS).any()
            assert np.array_equal(frame[KEYS+['y_true','fine_label']].to_numpy(),native[KEYS+['y_true','fine_label']].to_numpy())
            probability=frame[[f'prob_{n}' for n in NAMES]].to_numpy()
            assert np.isfinite(probability).all() and np.allclose(probability.sum(1),1,atol=2e-5)
            assert np.array_equal(probability.argmax(1),frame.y_pred)
            audits+=validate_run(root,arm,native,20260812,hz)
            common=meta[KEYS+['y_true','fine_label']].merge(frame,on=KEYS,validate='one_to_one',suffixes=('_ref',''))
            assert len(common)==110582 and np.array_equal(common.y_true,common.y_true_ref)
            for grid,data in [('native',frame),('common',common)]:
                for child,g in data.groupby('subject_id',sort=True):
                    rows.append({'participant':participants[child],'arm':arm,'model':label,'hz':hz,'seed':20260812,
                                 'evaluation':grid,'timestamps':len(g),**metrics(g)})
            sources.append({'arm':arm,'hz':hz,'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path)})
    frame=pd.DataFrame(rows);assert len(frame)==576
    old=pd.read_csv(PAPER/'data/S1_Data_subject_model_metrics.csv')
    check=frame[frame.hz.eq(50)&frame.evaluation.eq('common')].merge(old,on=['model','participant'],suffixes=('','_paper'))
    assert len(check)==144
    for key in METRICS:assert np.allclose(check[key],check[key+'_paper'],atol=1e-12),key
    rng=np.random.default_rng(20261095);idx=rng.integers(0,48,(10000,48))
    def ci(values):return np.quantile(np.asarray(values)[idx].mean(1),[.025,.975])
    summary=[]
    for (hz,arm,grid),g in frame.groupby(['hz','arm','evaluation'],sort=True):
        row={'hz':hz,'arm':arm,'evaluation':grid,'children':48,'timestamps':int(g.timestamps.sum())}
        for key in METRICS:
            values=g.sort_values('participant')[key].to_numpy();lo,hi=ci(values)
            row.update({key:values.mean(),key+'_lo':lo,key+'_hi':hi})
        summary.append(row)
    contrasts=[]
    for grid in ['common','native']:
        for key in METRICS:
            wide=frame[frame.evaluation.eq(grid)].pivot(index='participant',columns=['hz','arm'],values=key).sort_index()
            comparisons={f'30 minus 50 Hz: {arm}':wide[30,arm]-wide[50,arm] for arm in BASE}
            for hz in [30,50]:comparisons[f'Pretrained minus scratch: {hz} Hz']=wide[hz,'pretrained_finetune']-wide[hz,'scratch']
            comparisons['Initialization gain at 30 minus gain at 50 Hz']=(wide[30,'pretrained_finetune']-wide[30,'scratch'])-(wide[50,'pretrained_finetune']-wide[50,'scratch'])
            for label,values in comparisons.items():
                lo,hi=ci(values);contrasts.append({'evaluation':grid,'metric':key,'contrast':label,
                    'mean_difference':values.mean(),'ci_lo':lo,'ci_hi':hi,'children':48,
                    'interval_scope':'pointwise paired-child bootstrap, conditional on one retained training seed'})
    frame.to_csv(OUT/'participant_rate_metrics.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'rate_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_rate_contrasts.csv',index=False)
    # The paper archive receives only pseudonymous aggregated metrics, not model paths or weights.
    pd.DataFrame(audits).to_csv(OUT/'checkpoint_validation_internal.csv',index=False)
    (OUT/'prediction_source_hashes.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    report={'status':'PASS','children':48,'native_timestamps':112583,'common_timestamps':110582,
      'configurations':6,'all_288_final_checkpoint_hashes_match':len(audits)==288,
      'reference_identity_and_probability_checks':True,'original_50hz_paper_metrics_reproduced':True,
      'seed_count':1,'original_predictions_or_weights_modified':False,'new_p_values':False}
    (OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).query("evaluation=='common'")[["hz","arm","macro_f1","segment_f1_50","macro_mae_min"]].to_string(index=False))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
