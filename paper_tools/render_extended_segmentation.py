"""Render the broader segmentation figure from pseudonymous S6 summary tables."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

def render(paper):
    with zipfile.ZipFile(paper/"data/S6_Data_temporal_duration_segmentation.zip") as z:
        scores=pd.read_csv(io.BytesIO(z.read("model_summary.csv"))).set_index("model")
        bouts=pd.read_csv(io.BytesIO(z.read("bout_duration_strata.csv")))
    models=["XGBoost","HARNet5 pretrained","MonoSelfPAB","HARNet5+MS-TCN++"]
    labels=["XGBoost (183 features)","HARNet5 pretrained","MonoSelfPAB","HARNet5 + MS-TCN++"]
    colors=["#a35416","#3678a0","#8263a5","#087f78"]
    plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.labelsize":9,
                       "axes.titlesize":10,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
                       "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.75))
    strata=["<2 s","2-<5 s","5-<10 s",">=10 s"]
    for model,label,color in zip(models,labels,colors):
        axes[0].plot([10,25,50],[scores.loc[model,f"segment_f1_{k}"] for k in [10,25,50]],
                     marker="o",ms=4,lw=1.6,color=color,label=label)
        data=bouts[bouts.model.eq(model)].set_index("duration_stratum").loc[strata]
        axes[1].plot(range(4),100*data.missed_bout_fraction_child_mean,marker="o",ms=4,lw=1.6,color=color)
    axes[0].set(title="A  Segment overlap requirement",xlabel="Minimum temporal IoU (%)",ylabel="Mean child segment F1",
                xticks=[10,25,50],ylim=(0,.8))
    axes[1].set(title="B  Missed reference bouts",xlabel="Observed grid-bout duration (s)",
                ylabel="Mean child missed-bout fraction (%)",xticks=range(4),
                xticklabels=["<2","2 to <5","5 to <10",r"$\geq$10"],ylim=(0,65))
    for ax in axes:ax.grid(axis="y",alpha=.16)
    handles,legend_labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,ncol=2,loc="lower center",frameon=False,bbox_to_anchor=(.52,.005),fontsize=8.8)
    fig.subplots_adjust(left=.085,right=.985,bottom=.27,top=.90,wspace=.34)
    folder=paper/"figures"
    fig.savefig(folder/"Fig4.pdf",facecolor="white")
    fig.savefig(folder/"Fig4.svg",facecolor="white")
    buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=400,facecolor="white");buffer.seek(0)
    with Image.open(buffer) as im:
        rgb=im.convert("RGB");rgb.save(folder/"Fig4.png");rgb.save(folder/"Fig4.tif",dpi=(400,400),compression="tiff_lzw")
        record=dict(stem="Fig4",width_px=rgb.width,height_px=rgb.height,dpi=400,width_inches=7.5,height_inches=3.75,
                    rgb=True,compression="LZW",minimum_font_points=8.5,font="Arial",configurations_shown=4,
                    source="S6 Data: model_summary.csv, bout_duration_strata.csv")
    plt.close(fig)
    record["pdf_sha256"]=hashlib.sha256((folder/"Fig4.pdf").read_bytes()).hexdigest()
    record["tif_sha256"]=hashlib.sha256((folder/"Fig4.tif").read_bytes()).hexdigest()
    record["tif_bytes"]=(folder/"Fig4.tif").stat().st_size
    spec_path=paper/"provenance/figure_specifications.json"
    specifications=json.loads(spec_path.read_text())
    specifications=[record if x["stem"]=="Fig4" else x for x in specifications]
    spec_path.write_text(json.dumps(specifications,indent=2),encoding="utf-8")
    print(json.dumps(record))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--paper",type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args()
    render(args.paper)
