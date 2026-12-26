import json
import pytest
from jsonschema import Draft202012Validator,ValidationError
from src.config import ROOT
from src.contracts.spec import definitions,validator
from src.contracts.io import PublicBundle,read_table,TRAJ
from src.simulation.analytic import export


def test_schemas_match_generation(cfg,key,tmp_path):
    for name,doc in definitions().items():
        Draft202012Validator.check_schema(doc)
        path = ROOT/'schemas'/(name+'.schema.json')
        assert json.loads(path.read_text(encoding='utf8'))==doc
    export(tmp_path,cfg,key)
    path = tmp_path/'public'
    for f in path.glob('*.jsonl'):
        for line in f.read_text(encoding='utf8').splitlines():
            validator(f.stem).validate(json.loads(line))
    for f in path.glob('*.json'):
        validator(f.stem).validate(json.loads(f.read_text(encoding='utf8')))
    event = json.loads((tmp_path/'private/truth.json').read_text(encoding='utf8'))['event']
    validator('truth_events').validate(event)
    for r in read_table(tmp_path/'private/trajectory.parquet',TRAJ):
        validator('trajectory').validate(r)


def test_public_nested_oracle_rejected(cfg,key,tmp_path):
    bundle,_ = export(tmp_path,cfg,key)
    bundle.calibration[0]['source'] = {'true_bias':.1}
    with pytest.raises((ValueError,ValidationError)):
        bundle.validate()
    f = tmp_path/'public/frames.jsonl'
    lines = f.read_text(encoding='utf8').splitlines()
    r = json.loads(lines[0])
    r['pts'] = 8.75
    f.write_text('\n'.join([json.dumps(r),*lines[1:]]),encoding='utf8')
    with pytest.raises((ValueError,ValidationError)):
        PublicBundle.read(tmp_path/'public',True)
