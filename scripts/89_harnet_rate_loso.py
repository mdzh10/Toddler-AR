"""Controlled HARNet rate sensitivity using unchanged retained training loops.

Native labels/coordinates remain at 50 Hz. Only XYZ input sampling changes.
Original Experiment 61 assumes 50-Hz dense extraction even when training rate
changes; this adapter explicitly extracts 150-sample windows at canonical centers.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import random
import sys
import gc
import hashlib
import os
import numpy as np
import pandas as pd
import torch
import yaml
import h5py

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'89_harnet_rate_loso'

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj);return obj

def configuration(arm,seed,hz):
    c=yaml.safe_load((ROOT/'configs/61_harnet5_four_class_loso.yaml').read_text())
    c['output_directory']=f'89_harnet_rate_loso/{hz}hz_seed_{seed}/{arm}'
    c['experiment_name']='revision_rate_sensitivity'
    c['data']['model_sampling_hz']=hz;c['data']['resampling']='anti_aliased_polyphase' if hz==30 else 'identity_50hz'
    c['training']['seed']=seed;c['model']['arms']=[arm]
    c['revision_arm']=arm
    c['cache']['save_selection_features']=arm=='pretrained_finetune'
    c['cache']['save_final_development_features']=arm=='pretrained_finetune'
    if os.name=='nt':
        c['compute']['dataloader_workers']=0
        c['compute']['loader_runtime']='serial_persistent_iterator_windows_recovery'
    return c

def configure_base(base):
    original_build_loader=base.transfer.build_loader
    def runtime_loader(dataset,batch_size,training,workers,config,seed):
        if config['compute'].get('loader_runtime')=='serial_persistent_iterator_windows_recovery':
            from toddler_ar.serial_loader import build_serial_loader
            return build_serial_loader(dataset,batch_size,training,config,seed)
        return original_build_loader(dataset,batch_size,training,workers,config,seed)
    base.transfer.build_loader=runtime_loader
    def new_model(config):
        root,checkpoint=base.resolve_upstream(config)
        return base.build_harnet(arm=config['revision_arm'],upstream_root=root,checkpoint=checkpoint,
                                expected_checkpoint_sha256=config['upstream']['checkpoint_sha256'],context_seconds=5,
                                num_classes=4,adaptive_temporal_pool=True)
    def restore_checkpoint(path,model,optimiser,scheduler,scaler):
        ck=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model_state'],strict=True);optimiser.load_state_dict(ck['optimiser_state'])
        scheduler.load_state_dict(ck['scheduler_state']);scaler.load_state_dict(ck['scaler_state'])
        stopping=base.EarlyStoppingState(**ck['early_stopping'])
        torch.set_rng_state(ck['torch_rng_state']);torch.cuda.set_rng_state_all(ck['cuda_rng_state_all'])
        np.random.set_state(ck['numpy_rng_state']);random.setstate(ck['python_rng_state'])
        return int(ck['epoch'])+1,stopping
    @torch.inference_mode()
    def write_features(config,model,subjects,feature_dir,predictions):
        blocks=base.load_blocks(config)
        hz=int(config['data']['model_sampling_hz']);half=5*hz//2
        converted=base.load_converted(config,subjects)
        rows=[];batch=int(config['training']['embedding_batch_size'])
        if feature_dir is not None:feature_dir.mkdir(parents=True,exist_ok=True)
        model.eval()
        with h5py.File(ROOT/config['data']['timeline_h5'],'r') as handle:
            for subject in subjects:
                xyz=converted[subject].acceleration
                rec=handle['W1'][subject]
                if predictions:
                    labels=rec['y_behavior'][:].astype(int);valid=rec['valid_mask'][:].astype(bool);fine=rec['y_orig'][:]
                for key,start,stop in blocks[subject]:
                    # Identical physical five-second eligibility and global half-second grid at either rate.
                    first=((start+125+24)//25)*25
                    centers=np.arange(first,stop-125+1,25,dtype=np.int64)
                    if not len(centers):continue
                    inputcenters=centers*hz//50
                    assert np.all(centers*hz%50==0)
                    feats=[];probs=[]
                    for begin in range(0,len(centers),batch):
                        cur=inputcenters[begin:begin+batch]
                        windows=np.stack([xyz[c-half:c+half].T for c in cur]).astype(np.float32)
                        assert windows.shape[1:]==(3,5*hz)
                        with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=True):
                            pooled=model.temporal_pool(model.feature_extractor(torch.from_numpy(windows).cuda()))
                            logits=model.classifier(pooled.flatten(1))
                        feats.append(pooled[...,0].float().cpu().numpy());probs.append(torch.softmax(logits.float(),dim=1).cpu().numpy())
                    f,p=np.concatenate(feats),np.concatenate(probs)
                    assert np.isfinite(f).all() and np.isfinite(p).all()
                    if feature_dir is not None:
                        np.savez(feature_dir/f'{key}.npz',features=f.astype(np.float16),center_sample_50hz=centers)
                    if predictions:
                        assert valid[centers].all()
                        for i,c in enumerate(centers):
                            mask=valid[c-75:c+75]
                            row=dict(subject_id=subject,block_id=key,center_sample_50hz=int(c),timestamp_seconds=c/50,
                                     y_true=int(labels[c]),y_pred=int(p[i].argmax()),fine_label=int(fine[c]),
                                     window_purity_3s=float(np.mean(labels[c-75:c+75][mask]==labels[c])))
                            row.update({f'prob_{n}':float(p[i,j]) for j,n in enumerate(config['model']['class_names'])})
                            rows.append(row)
        return pd.DataFrame(rows)
    base.new_model=new_model;base.transfer.restore_checkpoint=restore_checkpoint;base.write_features=write_features

def preflight(base,config):
    # Audit geometry and reference identity for every child before optimization.
    baseline=pd.read_csv(ROOT/'61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv')
    blocks=base.load_blocks(config);rows=[]
    for subject,records in blocks.items():
        expected=baseline[baseline.subject_id.eq(int(subject))].center_sample_50hz.to_numpy(int)
        centers=np.concatenate([np.arange(((a+125+24)//25)*25,b-125+1,25,dtype=int) for key,a,b in records])
        assert np.array_equal(centers,expected),subject
        rows.append({'subject_id':subject,'centers':len(centers)})
    assert sum(r['centers'] for r in rows)==112583
    torch.manual_seed(int(config['training']['seed']))
    model,metadata=base.new_model(config);model=model.cuda().eval()
    x=torch.randn(2,3,5*config['data']['model_sampling_hz'],device='cuda')
    with torch.inference_mode():out=model(x)
    assert out.shape==(2,4) and torch.isfinite(out).all()
    # Verify the dense 50-Hz adapter reproduces the original implementation numerically.
    if config['data']['model_sampling_hz']==50:
        sample=np.random.default_rng(1).normal(0,.1,(400,3)).astype('float32')
        f,p,starts=base.block_outputs(model,sample,0,250,25,256,4)
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            batch=torch.from_numpy(np.stack([sample[s:s+250].T for s in starts])).cuda()
            feat=model.temporal_pool(model.feature_extractor(batch));logits=model.classifier(feat.flatten(1))
        assert np.allclose(f,feat[...,0].float().cpu().numpy(),atol=1e-6)
        assert np.allclose(p,torch.softmax(logits.float(),dim=1).cpu().numpy(),atol=1e-6)
    del model;gc.collect();torch.cuda.empty_cache()
    return {'status':'PASS','input_samples':5*config['data']['model_sampling_hz'],'native_centers':112583,
            'all_48_child_grids_match_retained_baseline':True,'model':metadata}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['pretrained_finetune','scratch'],required=True)
    parser.add_argument('--seed',type=int,default=20260812);parser.add_argument('--hz',type=int,choices=[30,50],default=30)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    base=module('revision89_base61','61_harnet5_four_class_loso.py');configure_base(base)
    config=configuration(args.arm,args.seed,args.hz);out=ROOT/config['output_directory'];out.mkdir(parents=True,exist_ok=True)
    (out/'config_snapshot.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    audit=preflight(base,config);base.write_json(out/'preflight.json',audit);print(json.dumps(audit),flush=True)
    if args.preflight_only:return
    runtime=base.transfer.configure_runtime(args.seed,int(config['compute']['dataloader_workers']))
    # Participant partitions and model initialization remain inherited from the retained protocol.
    base.write_json(out/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'runtime':runtime})
    for child in sorted(base.outer_assignment(config),key=int):
        directory=out/'children'/f'child_{child}'
        if (directory/'_COMPLETE').exists():continue
        directory.mkdir(parents=True,exist_ok=True);plan=base.selection_plan(config,child)
        base.write_json(out/'training_status.json',{'status':'running','stage':'selection_or_refit','child':child,'arm':args.arm,'hz':args.hz})
        selected=base.run_selection(config,plan,out,runtime)
        final=base.run_refit(config,plan,selected,directory,runtime)
        pred=base.run_test(config,plan,final,directory)
        reference=pd.read_csv(ROOT/'61_harnet5_four_class_loso/children'/f'child_{child}'/'predictions_held_out_child.csv')
        keys=['center_sample_50hz','y_true','fine_label']
        assert np.array_equal(pred[keys].to_numpy(),reference[keys].to_numpy()),child
        base.write_json(directory/'child_summary.json',{'child':child,'arm':args.arm,'hz':args.hz,'test_timestamps':len(pred),
                                                       'timestamp_reference_identity':True,'final_checkpoint_sha256':base.sha256_file(final)})
        (directory/'_COMPLETE').write_text(base.utc_now())
        print(json.dumps({'child':child,'arm':args.arm,'status':'complete'}),flush=True)
    base.aggregate(config,out)
    if args.arm=='scratch':
        import shutil
        shutil.copy2(out/'harnet5_loso_oof_predictions.csv',out/'harnet5_scratch_loso_oof_predictions.csv')
    base.write_json(out/'training_status.json',{'status':'complete','children':48,'updated_utc':base.utc_now()})
    (out/'_COMPLETE').write_text(base.utc_now())

if __name__=='__main__':main()
