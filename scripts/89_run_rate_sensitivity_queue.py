"""Run the predeclared 30-Hz sensitivity; preserve every final checkpoint."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'89_harnet_rate_loso'

def status(**fields):
    fields.update(controller_pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat())
    temporary=OUT/'queue_status.tmp.json';temporary.write_text(json.dumps(fields,indent=2),encoding='utf-8')
    os.replace(temporary,OUT/'queue_status.json')

def main():
    OUT.mkdir(exist_ok=True)
    spec=OUT/'ANALYSIS_SPEC.md'
    assert spec.exists(),'Write the rate analysis specification before training.'
    config=yaml.safe_load((ROOT/'configs/62_harnet5_mstcnpp_four_class_loso.yaml').read_text())
    config['output_directory']='89_harnet_rate_loso/30hz_seed_20260812/mstcnpp'
    config['data']['harnet5_loso_root']='89_harnet_rate_loso/30hz_seed_20260812/pretrained_finetune'
    configpath=OUT/'mstcnpp_30hz_config.yaml';configpath.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    stages=[('pretrained_30hz',[sys.executable,'scripts/89_harnet_rate_loso.py','--arm','pretrained_finetune','--hz','30']),
            ('scratch_30hz',[sys.executable,'scripts/89_harnet_rate_loso.py','--arm','scratch','--hz','30']),
            ('mstcnpp_30hz',[sys.executable,'scripts/62_harnet5_mstcnpp_four_class_loso.py','--config',str(configpath)])]
    completed=[]
    for name,command in stages:
        status(status='running',stage=name,completed_stages=completed,command=command)
        with (OUT/(name+'.log')).open('a',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status(status='failed',stage=name,exit_code=result.returncode,completed_stages=completed)
            raise SystemExit(result.returncode)
        completed.append(name)
    status(status='complete',completed_stages=completed)

if __name__=='__main__':main()
