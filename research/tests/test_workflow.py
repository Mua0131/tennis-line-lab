"""End-to-end GATE-only fixtures. The runner owns the formal role and the full budgets."""
from copy import deepcopy
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import pytest
from src.config import suite
from src.contracts.io import dump
from experiments import prepare, infer, scoring, summarize
from experiments.storage import manifest,parse,verify


def test_sealed_workflow(tmp_path,monkeypatch,cfg):
    study = deepcopy(cfg)
    study['planned_per_root']['cluster_bootstrap'] = 23
    study['study']['extensions'] = ['drag']
    keys = [k for k in suite(study,'gate') if k.session<4]
    assert len(keys)==12
    orig = prepare.cells
    def mini(cfg):
        return (z for z in orig(cfg) if z.fps==120 and z.slot in (0,3) and z.sigma_px==1)
    monkeypatch.setattr(prepare,'cells',mini)
    info = prepare.build(tmp_path,study,keys)
    assert info['parents']==12 and info['method_cells']==12 and info['unique_fits']==8
    pub = tmp_path/'input'
    before = manifest(pub)
    num = infer.run(pub,tmp_path/'predictions')
    assert num==8
    # Remove private labels from the inference workspace and replay identically.
    hidden = tmp_path/'private/events.parquet'
    hidden.rename(tmp_path/'withheld.parquet')
    infer.run(pub,tmp_path/'shadow')
    for j in parse(pub/'requests.json'):
        assert (tmp_path/'predictions'/(j+'.parquet')).read_bytes()==(tmp_path/'shadow'/(j+'.parquet')).read_bytes()
    (tmp_path/'withheld.parquet').rename(hidden)
    verify(pub,before)
    dump(tmp_path/'predictions.sha256.json',manifest(tmp_path/'predictions'))
    assert scoring.run(tmp_path)['rows']==144
    summarize.run(tmp_path,study,expected_n=12)
    main = pd.read_csv(tmp_path/'tables/midterm.csv')
    assert main.shape[0]==2 and main.iloc[0].D_max==0
    allscores = pd.read_csv(tmp_path/'tables/pooled.csv')
    assert len(allscores)==12
    for tag in ('main','drag'):
        case = pq.read_table(tmp_path/f'scored/{tag}_120_1_3_index.parquet').to_pandas()
        row = allscores[allscores.score==f'{tag}_120_1_3_index'].iloc[0]
        assert abs(row.D_median-np.median(case.displacement_mm))<1e-9
        assert abs(row.xy_rmse-np.mean(case.error_mm**2)**.5)<1e-9
    fake = parse(pub/'requests.json')
    fake[next(iter(fake))]['truth'] = 1.
    dump(pub/'requests.json',fake)
    with pytest.raises(RuntimeError):
        verify(pub,before)
    with pytest.raises(ValueError):
        infer.run(pub,tmp_path/'tamper')
