"""Recover development-only window curves from all retained classical LOSO logs."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import io

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'103_reviewer_reporting';CONTEXTS=[1,3,5,10,15]
MODELS=['LightGBM','RandomForest','XGBoost'];COLORS=['#3977b6','#915cb6','#c07827']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True)
    folds=read(ROOT/'03_subject_splits/outer_folds.csv');foldof={int(r['subject_id']):int(r['outer_fold']) for r in folds}
    ids={s:f'P{i+1:02}' for i,s in enumerate(sorted(foldof))};assert len(ids)==48
    scores=[];summaries=[];counts=[];sources=[]
    for model in MODELS:
        path=ROOT/f'60_classical_four_class_loso/out/fold_log_{model}.csv'
        rows=read(path);assert len(rows)==240
        sources.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path)})
        observed={}
        for child in sorted(ids):
            cr=[r for r in rows if int(r['subject_id'])==child];assert len(cr)==5
            assert sorted(int(r['context_s']) for r in cr)==CONTEXTS
            chosen=min(cr,key=lambda r:(-float(r['inner_macro_f1']),int(r['context_s'])))
            c=int(chosen['context_s']);observed[child]=c
            val=[s for s in ids if foldof[s]==(foldof[child]+1)%5]
            assert child not in val
            for r in cr:
                assert int(r['selected_context_s'])==c
                assert int(r['inner_val_children'])==len(val)
                assert int(r['inner_train_children'])==47-len(val)
                score=float(r['inner_macro_f1']);assert 0<=score<=1 and np.isfinite(score)
                scores.append({'model':model,'participant':ids[child],'window_seconds':int(r['context_s']),
                               'validation_child_mean_macro_f1':score,'validation_children':len(val),
                               'training_children':47-len(val),'selected_window_seconds':c})
        for c in CONTEXTS:
            vals=np.array([float(r['inner_macro_f1']) for r in rows if int(r['context_s'])==c])
            assert len(vals)==48
            summaries.append({'model':model,'window_seconds':c,'selection_fits':48,
                              'mean_validation_macro_f1':vals.mean(),'minimum':vals.min(),'maximum':vals.max()})
            counts.append({'model':model,'window_seconds':c,'selected_fits':sum(v==c for v in observed.values()),'total_fits':48})
    save('window_validation_scores.csv',scores);save('window_validation_summary.csv',summaries);save('window_selection_counts.csv',counts)
    plt.rcParams.update({'font.family':'Arial','font.size':9.2,'axes.titlesize':10,'axes.labelsize':9.2,
                         'legend.fontsize':9.2,'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.6),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.085,right=.985,bottom=.25,top=.88,wspace=.32)
    names={'LightGBM':'LightGBM','RandomForest':'Random forest','XGBoost':'XGBoost'}
    for i,(model,color) in enumerate(zip(MODELS,COLORS)):
        s=[r for r in summaries if r['model']==model];n=[r['selected_fits'] for r in counts if r['model']==model]
        axes[0].plot(CONTEXTS,[r['mean_validation_macro_f1'] for r in s],marker='o',ms=4,lw=1.4,color=color,label=names[model])
        x=np.arange(5)+(i-1)*.24
        axes[1].bar(x,n,width=.23,color=color,label=names[model])
        for xx,nn in zip(x,n):
            if nn:axes[1].text(xx,nn+.7,str(nn),ha='center',va='bottom',fontsize=8.8)
    axes[0].set_xticks(CONTEXTS);axes[0].set_xlabel('Window length (s)');axes[0].set_ylabel('Mean validation macro-F1')
    axes[0].set_title('A  Development performance',loc='left');axes[0].grid(axis='y',alpha=.18)
    axes[1].set_xticks(np.arange(5),CONTEXTS);axes[1].set_xlabel('Selected window length (s)')
    axes[1].set_ylabel('LOSO fits selecting window');axes[1].set_ylim(0,38);axes[1].set_title('B  Locked choices',loc='left')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.52,.015))
    fig.savefig(OUT/'AppendixFigE.pdf',facecolor='white')
    b=io.BytesIO();fig.savefig(b,format='png',dpi=400,facecolor='white');b.seek(0);im=Image.open(b).convert('RGB')
    im.save(OUT/'AppendixFigE.png');im.save(OUT/'AppendixFigE.tif',compression='tiff_lzw',dpi=(400,400));plt.close(fig)
    report={'status':'PASS','models':MODELS,'contexts_seconds':CONTEXTS,'records':len(scores),'fits_per_model':48,
            'all_choices_reproduced_from_development_scores':True,'held_out_child_excluded_from_validation':True,
            'new_training':False,'test_scores_used_for_selection':False,'original_selected_models_changed':False,
            'confidence_intervals_added':False,'dependence':'Selection fits reuse validation children; curves are descriptive, not independent-replicate inference.',
            'source_logs':sources,'selected_counts':counts}
    (OUT/'window_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','rows':len(scores),'summary':summaries,'counts':counts},indent=2))
if __name__=='__main__':main()
