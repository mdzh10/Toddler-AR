"""Re-render the retained paper signal cases with their full nominal context and references."""
from pathlib import Path
import argparse
import io
import json
import hashlib
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import welch

NAMES=['CARRIED','SED','LPA','MVPA'];COLORS=['#915cb6','#3977b6','#dc9a28','#ce4d45']
AXIS=['#087f8c','#3977b6','#c07827']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--paper',type=Path,required=True)
    parser.add_argument('--figures',nargs='+',choices=['Fig7','AppendixFigD'],default=['Fig7','AppendixFigD'])
    args=parser.parse_args();root=args.project;paper=args.paper
    for sub in ['figures','provenance']:(paper/sub).mkdir(parents=True,exist_ok=True)
    meta=pd.read_parquet(root/'74_four_class_loso_error_analysis/timestamp_context_and_signal.parquet')
    cases=pd.read_csv(root/'80_subject_fine_activity_error_analysis/examples.csv').set_index('case_id')
    primary=pd.read_csv(root/'62_harnet5_mstcnpp_four_class_loso/harnet5_mstcnpp_loso_oof_predictions.csv')
    harnet=pd.read_csv(root/'61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv')
    pred=primary.merge(harnet[['subject_id','center_sample_50hz','y_pred']].rename(columns={'y_pred':'harnet_pred'}),
                       on=['subject_id','center_sample_50hz'],validate='one_to_one')
    ids={s:f'P{i+1:02}' for i,s in enumerate(sorted(meta.subject_id.unique()))}
    plt.rcParams.update({'font.family':'Arial','font.size':9.2,'axes.labelsize':9.2,'axes.titlesize':9.2,
                         'xtick.labelsize':9.2,'ytick.labelsize':9.2,'legend.fontsize':9.2,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    groupmap=ListedColormap(COLORS);groupmap.set_bad('#ddd');groupnorm=BoundaryNorm(np.arange(-.5,4.5),4)
    finecolors=list(plt.get_cmap('tab20').colors)+list(plt.get_cmap('tab20b').colors[:4])
    finemap=ListedColormap(finecolors);finemap.set_bad('#ddd');finenorm=BoundaryNorm(np.arange(-.5,24.5),24)
    windows=[];assets=[]
    with h5py.File(root/'57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5','r') as source:
        for stem,caseids,psd in [('Fig7',['case_06','case_09'],False),('AppendixFigD',['case_12'],True)]:
            if stem not in args.figures:continue
            show_fine=stem!='Fig7'
            n=len(caseids);height=8.0 if n==2 else 7.6
            fig=plt.figure(figsize=(7.5,height));outer=fig.add_gridspec(n,1,left=.14,right=.985,top=.95,bottom=.155,hspace=.40)
            axes={}
            for pair,caseid in enumerate(caseids):
                case=cases.loc[caseid];count=5 if psd else 4
                grid=outer[pair].subgridspec(count,2,height_ratios=([1.5,.72,1.02,.95,1.] if psd else [1.5,.72,1.02,1.]),
                                           hspace=.13 if not psd else .52,wspace=.13)
                for row in range(count):
                    axes[pair,row,0]=fig.add_subplot(grid[row,0]);axes[pair,row,1]=fig.add_subplot(grid[row,1],sharey=axes[pair,row,0])
                    axes[pair,row,1].tick_params(labelleft=False)
                for col,index in enumerate([int(case.row_id),int(case.control_row_id)]):
                    r=meta.loc[index];sid=int(r.subject_id);c=int(r.center_sample_50hz)
                    rec=source['W1'][str(sid)];a=int(r.block_start_sample);b=int(r.block_end_sample)
                    # Dense centers are restricted to their physical annotation block.
                    blockpred=pred[pred.subject_id.eq(sid)&pred.block_id.eq(r.block_id)].sort_values('center_sample_50hz')
                    first=max(c-1125,int(blockpred.center_sample_50hz.min()))
                    last=min(c+1125,int(blockpred.center_sample_50hz.max()))
                    start=first-125;stop=last+125
                    assert a<=start<stop<=b and start>=c-1250 and stop<=c+1250
                    x=rec['X_raw'][start:stop].astype(float);t=(np.arange(start,stop)-c)/50
                    y=rec['y_behavior'][start:stop].astype(int);fine=rec['y_orig'][start:stop].astype(int)
                    valid=rec['valid_mask'][start:stop].astype(bool)
                    assert valid.all() and np.isfinite(x).all()
                    local=blockpred[blockpred.center_sample_50hz.between(start,stop-1)]
                    tp=(local.center_sample_50hz.to_numpy()-c)/50
                    selected=local[local.center_sample_50hz.eq(c)].iloc[0]
                    tag=chr(65+pair)+'  ' if col==0 else ''
                    title=(tag+ids[sid]+': '+r.fine_activity+' → '+NAMES[int(selected.y_pred)]) if show_fine else (
                        tag+ids[sid]+': '+NAMES[int(selected.y_true)]+' → '+NAMES[int(selected.y_pred)]+
                        '\nObserved activity: '+r.fine_activity)
                    axes[pair,0,col].set_title(title,loc='left',pad=7)
                    for k in range(3):axes[pair,0,col].plot(t,x[:,k],lw=.55,color=AXIS[k],label='XYZ'[k])
                    axes[pair,1,col].plot(t,np.linalg.norm(x,axis=1),color='#18364b',lw=.65)
                    axes[pair,1,col].axhline(1,color='#aaa',lw=.55)
                    ribbon=axes[pair,2,col];ribbon.set_facecolor('#ddd')
                    edges=(np.arange(start,stop+1)-c)/50
                    ribbon.pcolormesh(edges,[-.48,.48],np.ma.masked_where(~valid,y)[None,:],cmap=groupmap,norm=groupnorm,rasterized=True)
                    if show_fine:
                        ribbon.pcolormesh(edges,[.52,1.48],np.ma.masked_where(~valid,fine)[None,:],cmap=finemap,norm=finenorm,rasterized=True)
                    bedges=np.r_[tp-.25,tp[-1]+.25]
                    for j,column in ([(2,'harnet_pred'),(3,'y_pred')] if show_fine else [(1,'harnet_pred'),(2,'y_pred')]):
                        ribbon.pcolormesh(bedges,[j-.48,j+.48],local[column].to_numpy()[None,:],cmap=groupmap,norm=groupnorm,rasterized=True)
                    reference=fine if show_fine else y
                    change=np.r_[0,np.flatnonzero(np.diff(reference)!=0)+1,len(reference)]
                    for left,right in zip(change[:-1],change[1:]):
                        if (right-left)/50>=(3 if show_fine else 5):
                            text=f'F{fine[left]:02}' if show_fine else NAMES[int(y[left])]
                            ribbon.text(((start+(left+right)/2)-c)/50,1 if show_fine else 0,text,ha='center',va='center',fontsize=8.8,
                                        bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':.2})
                    ribbon.set_yticks([0,1,2,3] if show_fine else [0,1,2],
                                     ['Reference','Fine code','HARNet5','+ MS-TCN++'] if show_fine else ['Ground truth','HARNet5','+ MS-TCN++'])
                    ribbon.set_ylim(3.5 if show_fine else 2.5,-.5)
                    for k,name in enumerate(NAMES):
                        axes[pair,3,col].plot(tp,local[f'prob_{name}'],color=COLORS[k],lw=.85,label=name)
                        axes[pair,3,col].scatter([0],[selected[f'prob_{name}']],color=COLORS[k],s=9,zorder=4)
                    axes[pair,3,col].set_ylim(-.03,1.03)
                    for row in range(4):
                        ax=axes[pair,row,col];ax.set_xlim(-25,25);ax.set_xticks([-20,-10,0,10,20]);ax.axvline(0,color='#444',lw=.65,ls='--')
                        if row!=2:ax.axvspan(-2.5,2.5,color='#7291a5',alpha=.12);ax.grid(alpha=.12)
                        for lo,hi in [(-25,(start-c)/50),((stop-c)/50,25)]:
                            if hi>lo:ax.axvspan(lo,hi,facecolor='#ddd',alpha=.65,hatch='//',edgecolor='#aaa',lw=0)
                        if row<3:ax.tick_params(labelbottom=False)
                    axes[pair,3,col].set_xlabel('Time from selected center (s)',labelpad=2)
                    if psd:
                        core=rec['X_raw'][c-125:c+125].astype(float)
                        f,power=welch(core,fs=50,axis=0,nperseg=250,noverlap=0,detrend='constant');band=(f>=.4)&(f<=10)
                        axes[pair,4,col].semilogy(f[band],np.maximum(power.sum(1)[band],1e-12),color='#18364b',lw=.9)
                        axes[pair,4,col].set_xlim(.4,10);axes[pair,4,col].set_xlabel('Frequency, central 5 s (Hz)')
                    windows.append({'figure':stem,'case_id':caseid,'column':col,'row_id':index,'participant':ids[sid],
                                    'center_sample_50hz':c,'context_start_sample':start,'context_stop_sample_exclusive':stop,
                                    'nominal_raw_context_seconds':50,'available_raw_context_seconds':(stop-start)/50,
                                    'actual_context_left_seconds':(start-c)/50,'actual_context_right_seconds':(stop-c)/50,
                                    'same_selected_case_and_center':True,'reference_group_and_fine_timelines':show_fine,
                                    'reference_group_timeline':True,'fine_activity_timeline':show_fine})
                for row,label in [(0,'XYZ (g)'),(1,'|a| (g)'),(3,'Probability')]:axes[pair,row,0].set_ylabel(label)
                if psd:axes[pair,4,0].set_ylabel('PSD (g²/Hz)')
            axes[0,0,0].legend(ncol=3,loc='upper right',handlelength=.7,columnspacing=.6,fontsize=8.8)
            handles,labels=axes[0,3,0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.55,.012),columnspacing=1.1)
            note=('Shading: central 5 s. Fine codes: S1 Appendix Table C. Hatched edges: unavailable context.' if show_fine else
                  'Titles: ground truth → HARNet5 + MS-TCN++ prediction at selected center. Shading: central 5 s.\nHatched edges: unavailable context.')
            fig.text(.55,.065,note,ha='center',fontsize=8.8)
            folder=paper/'figures';fig.savefig(folder/(stem+'.pdf'),facecolor='white')
            buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=400,facecolor='white');buffer.seek(0)
            im=Image.open(buffer).convert('RGB');im.save(folder/(stem+'.tif'),compression='tiff_lzw',dpi=(400,400));im.save(folder/(stem+'.png'))
            assets.append({'stem':stem,'width_px':im.width,'height_px':im.height,'dpi':400,'rgb':True,'compression':'LZW',
                           'minimum_font_points':8.8,'source':'tools/render_full_context_signals.py',
                           'pdf_sha256':hashlib.sha256((folder/(stem+'.pdf')).read_bytes()).hexdigest()})
            plt.close(fig)
    window_path=paper/'provenance/full_context_signal_windows.csv'
    if window_path.exists():
        prior=pd.read_csv(window_path)
        windows=prior[~prior.figure.isin(args.figures)].to_dict('records')+windows
    pd.DataFrame(windows).sort_values(['figure','case_id','column']).to_csv(window_path,index=False)
    asset_path=paper/'provenance/full_context_signal_assets.json'
    if asset_path.exists():assets=[a for a in json.loads(asset_path.read_text()) if a['stem'] not in args.figures]+assets
    asset_path.write_text(json.dumps(assets,indent=2),encoding='utf-8')
    print(json.dumps({'figures':[a['stem'] for a in assets],'unchanged_selected_windows':len(windows),'reference_timelines':True},indent=2))

if __name__=='__main__':main()
