"""Render Fig 2 from one documented recording and an AI-generated schematic only."""
from pathlib import Path
import argparse,hashlib,json
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

ACTIVITIES=[(23,'Walking'),(3,'Crawling'),(21,'Standing'),(16,'Sitting'),(0,'Being carried')]
COLORS=['#087f8c','#3977b6','#c07827']
FS=50;N=500
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--paper',type=Path,required=True)
    args=parser.parse_args();paper=args.paper
    for sub in ['figures','provenance']:(paper/sub).mkdir(parents=True,exist_ok=True)
    source=args.project/'57_four_group_onefold/data/toddler_continuous_50hz_four_group.h5'
    records=[];candidates=[];chosen=None
    with h5py.File(source,'r') as f:
        ids=sorted(f['W1'].keys(),key=int)
        for index,sid in enumerate(ids):
            rec=f['W1'][sid];y=rec['y_orig'][:];valid=rec['valid_mask'][:].astype(bool)
            bounds=np.r_[0,np.flatnonzero((np.diff(y)!=0)|(valid[1:]!=valid[:-1]))+1,len(y)]
            runs={c:[(int(a),int(b)) for a,b in zip(bounds[:-1],bounds[1:]) if valid[a] and y[a]==c and b-a>=N] for c,_ in ACTIVITIES}
            if all(runs.values()):
                candidates.append(f'P{index+1:02}')
                if chosen is None:
                    chosen=f'P{index+1:02}'
                    for c,name in ACTIVITIES:
                        a,b=sorted(runs[c],key=lambda r:(-(r[1]-r[0]),r[0]))[0]
                        start=a+(b-a-N)//2;stop=start+N;x=rec['X_raw'][start:stop].astype(float)
                        assert np.isfinite(x).all() and valid[start:stop].all() and (y[start:stop]==c).all()
                        records.append({'activity':name,'fine_code':f'F{c:02}','participant':chosen,
                            'start_sample_50hz':start,'stop_sample_exclusive_50hz':stop,'start_seconds':start/FS,
                            'stop_seconds_exclusive':stop/FS,'bout_start_seconds':a/FS,'bout_stop_seconds_exclusive':b/FS,
                            'n_samples':N,'xyz_float64_sha256':hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),'x':x})
    assert chosen is not None,'No recording contains all five valid 10-second activities'
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(7.5,5.8),facecolor='white')
    grid=fig.add_gridspec(3,2,left=.085,right=.99,bottom=.075,top=.95,wspace=.22,hspace=.55)
    mainax=fig.add_subplot(grid[0,0]);mainax.set_title('A  Hip placement',loc='left',fontweight='bold');mainax.axis('off')
    illustration=mainax.inset_axes([0,0,.61,1]);illustration.imshow(Image.open(paper/'assets/figure2_placement.png'));illustration.axis('off')
    triad=mainax.inset_axes([.65,.05,.33,.68]);triad.set(xlim=(-.2,1.1),ylim=(-.38,1.08));triad.set_aspect('equal');triad.axis('off')
    # Circle/dot denotes an axis normal to the page, rather than a downward arrow.
    triad.annotate('',(.88,0),(0,0),arrowprops={'arrowstyle':'->','lw':1.5,'color':COLORS[0]})
    triad.annotate('',(0,.85),(0,0),arrowprops={'arrowstyle':'->','lw':1.5,'color':COLORS[1]})
    triad.add_patch(Circle((0,0),.105,fill=False,lw=1.4,color=COLORS[2]));triad.plot(0,0,'o',ms=2.5,color=COLORS[2])
    triad.text(.92,0,'X',va='center',color=COLORS[0],weight='bold');triad.text(0,.93,'Y',ha='center',color=COLORS[1],weight='bold')
    triad.text(.18,-.19,'Z: out of page',ha='left',fontsize=8,color=COLORS[2])
    mainax.text(.8,.98,'Device axes\n(schematic)',ha='center',va='top',fontsize=8,transform=mainax.transAxes)
    lower=min(float(r['x'].min()) for r in records);upper=max(float(r['x'].max()) for r in records)
    limit=max(1.5,np.ceil(max(abs(lower),abs(upper))*2)/2)
    for i,row in enumerate(records,1):
        ax=fig.add_subplot(grid[i//2,i%2]);t=np.arange(N)/FS
        for k in range(3):ax.plot(t,row['x'][:,k],lw=.65,color=COLORS[k],label='XYZ'[k])
        ax.set(xlim=(0,10),ylim=(-limit,limit),xlabel='Time (s)',ylabel='Acceleration (g)')
        ax.set_xticks(np.arange(0,11,2));ax.grid(alpha=.12);ax.axhline(0,color='#999',lw=.4,zorder=0)
        ax.set_title(chr(65+i)+'  '+row['activity'],loc='left',fontweight='bold')
        ax.legend(loc='upper right',ncol=3,frameon=False,handlelength=1.2,columnspacing=.7,fontsize=8)
    out=paper/'figures';fig.savefig(out/'Fig2.pdf',metadata={'Title':'Hip placement and measured triaxial signal examples','Creator':'Measured signals plotted in Python; AI-generated placement schematic only'})
    fig.savefig(out/'Fig2.svg');fig.savefig(out/'Fig2.png',dpi=400)
    with Image.open(out/'Fig2.png') as im:im.convert('RGB').save(out/'Fig2.tif',compression='tiff_lzw',dpi=(400,400))
    plt.close(fig)
    selection={'participant':chosen,'eligible_participants':candidates,'selection':'First paper-coded eligible recording; middle 10 seconds of its longest valid bout for each activity; earlier bout breaks ties.',
        'sampling_hz':FS,'source_dataset':'W1/<recording>/X_raw','source_hdf5_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'gravity_retained':True,'anatomical_reorientation_applied':False,'channel_colors':dict(zip('XYZ',COLORS)),
        'shared_y_limits_g':[-limit,limit],'signals_ai_generated':False,'illustration_ai_generated':True,
        'intervals':[{k:v for k,v in row.items() if k!='x'} for row in records]}
    (paper/'provenance/figure2_signal_selection_2026-10-22.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    print(json.dumps({'participant':chosen,'eligible':candidates,'y_limits':[-limit,limit],'signals':len(records),'samples_each':N}))

if __name__=='__main__':main()
