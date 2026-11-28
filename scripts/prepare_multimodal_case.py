"""Prepare the documented converter replay with overlapping FC and sMRI evidence.

Run from the repository root after importing FC and sMRI. Input case selection
and display-alias mapping are read from the local, ignored case manifest.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from agentic_ad.contracts import Event, read_events
from agentic_ad.adni import write_events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-dir', default='data/case_replay')
    p.add_argument('--fc', default='data/processed/fc_schaefer_case_events.jsonl')
    p.add_argument('--smri', default='data/processed/smri_events.jsonl')
    p.add_argument('--out', default='data/processed/combined_events.jsonl')
    a = p.parse_args()
    manifest = json.loads((Path(a.case_dir)/'manifest.json').read_text())
    patient = manifest['source_participant']
    events = []
    for e in read_events(Path(a.case_dir)/'events.jsonl'):
        if e.patient not in (patient, manifest['alias']):
            raise ValueError('Unexpected participant in case replay')
        events.append(replace(e, patient=patient))
    counts = {}
    for path in (a.fc, a.smri):
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                row = json.loads(line)
                if row['patient'] != patient: continue
                if not manifest['start'] <= row['available_at'] <= manifest['end']: continue
                e = Event(**row)
                events.append(e)
                counts[e.modality] = counts.get(e.modality, 0) + 1
    if len({e.evidence_id for e in events}) != len(events):
        raise ValueError('Duplicate case evidence')
    write_events(events, a.out)
    report = {'events':len(events), 'added':counts,
              'selection':'Previously selected converter; illustrative workflow, not evaluation',
              'identity_mapping':'Display alias mapped to source PTID using local case manifest',
              'dates':'Original modality dates preserved; no nearest-visit matching'}
    Path(a.out+'.audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
