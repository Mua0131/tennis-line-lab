"""Check a full, same-machine replay against a compact numerical reference, never update it."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare(reference,run):
    pairs = {}
    for section in ('input','private','predictions','scored','tables'):
        index = section+'.sha256.json'
        expected = load(reference/index)
        if sha(reference/index)!=load(reference/'complete.json')['numerical_results'][section]:
            raise ValueError('Corrupt reference '+index)
        present = load(run/index)
        # Timing, hardware, logs and PDF generation dates intentionally vary between executions.
        keep = [k for k in sorted(expected.keys()|present.keys()) if k!='runtime.json']
        if section!='predictions' and len(keep)!=len(expected):
            raise ValueError('Unexpected files in '+section)
        errors = [k for k in keep if k not in expected or k not in present or
                  expected[k]!=present[k] or sha(run/section/k)!=expected[k]]
        if errors:
            raise ValueError(f'Mismatch {section}: {errors[:3]}')
        pairs[section] = len(keep)
    if load(reference/'source.sha256.json')!=load(run/'source.sha256.json'):
        raise ValueError('Different frozen numerical code')
    if not load(run/'verified.json')['checks_passed']:
        raise ValueError('Independent checks missing')
    for folder in ['figures','tables']:
        source = reference/'report'/folder
        targets = sorted(p.name for p in source.iterdir() if p.is_file())
        if not targets or not all(sha(source/t)==sha(run/'report'/folder/t) for t in targets):
            raise ValueError('Presentation differs in '+folder)
        pairs['report_'+folder] = len(targets)
    return dict(reference=reference.name,reproduction=run.name,same_frozen_sources=True,
                exact_matches=pairs,scope='Byte comparison excluding elapsed times, platform logs and report date/time fields.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reference',type=Path)
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference,args.run),indent=2))
