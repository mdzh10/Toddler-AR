"""Render Fig 1 (workflow), Fig 4 (segmentation) and S1 Fig D (child-level macro-F1).

    python paper_tools/render_seven_configuration_figures.py --paper <folder>

<folder> is either the manuscript folder (data/S1_Data_subject_model_metrics.csv and
data/S6_Data_temporal_duration_segmentation.zip) or the folder of published supporting information
(S1_Data.csv and S6_Data.zip). The figures are written to <folder>/figures/; S1 Fig D is saved as
AppendixFigB. S1 Fig D shows the seven configurations of S1 Data; MS-TCN++ on raw acceleration is
summarized in S1 Appendix instead.
"""
from pathlib import Path
import argparse
import importlib.util
import io
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

KEEP={'LightGBM','RandomForest','XGBoost','HARNet5 pretrained','HARNet5 scratch','HARNet5+MS-TCN++','MonoSelfPAB'}
SHORT={'LightGBM':'LightGBM','RandomForest':'Random forest','XGBoost':'XGBoost',
       'HARNet5 pretrained':'HARNet5 pretrained','HARNet5 scratch':'HARNet5 scratch',
       'HARNet5+MS-TCN++':'HARNet5 + MS-TCN++','MonoSelfPAB':'MonoSelfPAB'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--paper',type=Path,required=True);args=parser.parse_args()
    paper=args.paper;out=paper/'figures';out.mkdir(parents=True,exist_ok=True);rows=[]
    here=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('paper_workflow93',here/'render_methods_figures.py')
    methods=importlib.util.module_from_spec(spec);spec.loader.exec_module(methods)
    rows.append(methods.save(methods.workflow(),out,'Fig1'))
    plt.rcParams.update({'font.family':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
                         'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    def save(fig,stem):
        fig.savefig(out/(stem+'.pdf'),facecolor='white')
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=400,facecolor='white');buf.seek(0)
        with Image.open(buf) as im:
            rgb=im.convert('RGB');rgb.save(out/(stem+'.tif'),compression='tiff_lzw',dpi=(400,400));rgb.save(out/(stem+'.png'))
            rows.append({'stem':stem,'width_px':rgb.width,'height_px':rgb.height,'dpi':400,'rgb':True,'compression':'LZW','configurations':7})
        plt.close(fig)
    extended_spec=importlib.util.spec_from_file_location('extended_segmentation',here/'render_extended_segmentation.py')
    extended=importlib.util.module_from_spec(extended_spec);extended_spec.loader.exec_module(extended);extended.render(paper)
    s1=paper/'data/S1_Data_subject_model_metrics.csv'
    p=pd.read_csv(s1 if s1.exists() else paper/'S1_Data.csv')
    assert set(p.model)==KEEP and len(p)==48*7
    matrix=p.pivot(index='participant',columns='model',values='macro_f1')
    order=p.groupby('model').macro_f1.mean().sort_values(ascending=False).index
    participants=matrix['HARNet5+MS-TCN++'].sort_values().index
    fig,ax=plt.subplots(figsize=(7.5,8.5));im=ax.imshow(matrix.loc[participants,order],vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    ax.set_yticks(range(48),participants);ax.set_xticks(range(7),[SHORT[n] for n in order],rotation=60,ha='right')
    ax.set_ylabel('Participant (ordered by HARNet5 + MS-TCN++ macro-F1)')
    fig.subplots_adjust(left=.10,right=.88,bottom=.23,top=.99)
    cax=fig.add_axes([.91,.30,.02,.5]);fig.colorbar(im,cax=cax,label='Macro-F1');save(fig,'AppendixFigB')
    (out/'seven_configuration_figure_sources.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('Updated Fig1, Fig4 and AppendixFigB for seven configurations.')

if __name__=='__main__':main()
