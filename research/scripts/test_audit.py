"""Negative tests of the validator, independent of scored trajectories."""
from pathlib import Path
import io,json
import numpy as np
import pytest
from scripts.integrity import numeric_token,parse_bytes,safe_ref,csv_stats,arrays,check

@pytest.mark.parametrize("token",["-inf","NaN","infinity","-1e410"," +Inf "])
def test_csv_numeric_guard(token):
    with pytest.raises(ValueError):
        csv_stats(("condition,value\nA,"+token+"\n").encode(),Path("test.csv"))

@pytest.mark.parametrize("synthetic",[b'{"x":NaN}',b'{"x":-Infinity}',b'{"x":1e400}',b'{"x":"nan"}',b'{"x":1,"x":2}'])
def test_json_guard(synthetic):
    with pytest.raises(ValueError):parse_bytes(synthetic,'unit_test')

def test_csv_structure_and_not_applicable():
    with pytest.raises(ValueError):csv_stats(b'x,y\n1\n',Path('short.csv'))
    with pytest.raises(ValueError):csv_stats(b'x,x\n1,2\n',Path('duplicated.csv'))
    v=csv_stats(b'band,rate,status\n"(100,inf)",NA,no_solution\n',Path('bands.csv'))
    assert v['not_applicable']==1 and not v['blank_cells']

@pytest.mark.parametrize('v',[np.array([0.,np.nan]),np.array([0.,np.inf]),np.array([object()])])
def test_numpy_guard(v):
    data=io.BytesIO()
    np.savez(data,signal=v)
    with pytest.raises(ValueError):arrays(data.getvalue(),'test_archive')

@pytest.mark.parametrize('key',['../anchor','/absolute','sub/../../secret','C:/anywhere','..\\dir'])
def test_receipt_paths(key):
    with pytest.raises(ValueError):safe_ref(Path('project'),key)

def test_empty_artifact(tmp_path):
    p=tmp_path/'result.pdf'
    p.touch()
    with pytest.raises(ValueError):check(p)

def test_document_numbers(tmp_path):
    p=tmp_path/'report.md'
    p.write_text('| signal | NaN |',encoding='utf8')
    with pytest.raises(ValueError):check(p)
