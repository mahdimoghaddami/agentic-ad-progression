"""Offline integration check using the repository's local converter and source files.

Outputs contain participant data and belong under the ignored runs/ directory.
This does not train a predictor or establish clinical accuracy.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentic_ad.adni import TABLES, find, write_events
from agentic_ad.contracts import read_events
from agentic_ad.dti import export_existing
from agentic_ad.imaging import smri_events
from agentic_ad.engine import replay
from agentic_ad.evaluation import evaluate
from agentic_ad.trace import export_trace
from agentic_ad.experts import Toolbox
from agentic_ad.tools import ToolContext, REGISTRY
from agentic_ad.store import read_log

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    schema={}
    for name,(_,date,fields) in TABLES.items():
        paths=find(root/'data/clinical',name)
        if len(paths)!=1:raise ValueError(f'{name}: expected one source CSV')
        with paths[0].open(encoding='utf-8-sig',newline='') as handle:header=next(csv.reader(handle))
        missing=[k for k in ('PTID',date,*fields) if k not in header]
        if missing:raise ValueError(f'{name}: missing {missing}')
        schema[name]='passed'
    manifest=json.loads((root/'data/case_replay/manifest.json').read_text(encoding='utf-8'))
    subject=manifest['source_participant']
    dti=export_existing(root/'data/dti/roi',root/'data/dti/tract',out/'dti_events.jsonl',{subject})
    smri=smri_events(root/'data/sMRI_features',{subject})
    write_events(smri,out/'smri_events.jsonl')
    fresh={e.evidence_id:e for e in [*smri,*read_events(out/'dti_events.jsonl')]}
    events=[fresh.get(e.evidence_id,e) for e in read_events(root/'data/processed/combined_events.jsonl')]
    if {e.patient for e in events}!={subject}:raise ValueError('Unexpected participant mapping')
    write_events(events,out/'events.jsonl')
    cutoff=max(e.available_at for e in events)
    toolbox=Toolbox({'branches':{m:{} for m in ('clinical','dti','smri','fc')}})
    inspected={name:toolbox.run(name,events,subject,cutoff,ToolContext(atlas_verified=False),'37' if name=='inspect_region' else '') for name in REGISTRY}
    (out/'tool_outputs.json').write_text(json.dumps(inspected,indent=2),encoding='utf-8')
    config=json.loads((root/'configs/multimodal_workflow.json').read_text(encoding='utf-8'))
    config['provider']={'plugin':'agentic_ad.providers:MockProvider'}
    config['planning']={'enabled':True,'mode':'rules','max_steps':2}
    result=replay(events,config,out/'mock.sqlite')
    for key in ('provider_errors','tool_errors','planning_errors'):
        if result[key]:raise AssertionError(f'{key}: {result[key]}')
    metrics=evaluate(out/'mock.sqlite')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    export_trace(out/'mock.sqlite',out/'trace')
    rows=read_log(out/'mock.sqlite')
    report={'clinical_tables':schema,'refreshed_dti_visits':dti['events'],'refreshed_smri_visits':len(smri),
            'tools_exercised':len(inspected),'replay':result,
            'max_context_characters':max(row['payload'].get('context_characters',0) for row in rows),
            'scanner_metadata_present':any('qc.scanner_manufacturer' in e.values for e in smri),
            'notice':'Real data, mock reporting, preset probabilities; workflow validation only'}
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
