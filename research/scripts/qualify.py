"""Supplementary nominal-clock regression. No write to an earlier gate or scored panel."""
from pathlib import Path
from dataclasses import replace
import xml.etree.ElementTree as ET
import subprocess,sys,os
import numpy as np
from src.config import ROOT
from src.acquisition.panel import SEEDS,draws,panel
from src.joint.engine import registry,estimate
from studies.ledger import put,write_rows,receipt,verify_receipt,digest
from studies.records import frozen

def supplement(run):
    folder=run/'checks/validation'
    if (folder/'done.json').exists():return verify_receipt(folder/'done.json')
    folder.mkdir(parents=True,exist_ok=False)
    xml=folder/'pytest.xml'
    check=subprocess.run([sys.executable,'-B','-m','pytest','-q','scripts/test_audit.py','--junitxml',str(xml)],
                        cwd=ROOT,capture_output=True,encoding='utf8',errors='replace')
    (folder/'pytest.log').write_text(check.stdout+check.stderr,encoding='utf8')
    check.check_returncode()
    meta=ET.parse(xml).find('.//testsuite').attrib
    assert int(meta['tests'])>=21 and not sum(int(meta[k]) for k in ('errors','skipped','failures'))
    put(folder/'results.json',meta)
    cfg=frozen(run)['chosen']['B3']
    rows=[]
    for seed in SEEDS:
        d=draws(2,'gate',97241,seed,128)
        for views in (2,3,4):
            for sync in (True,False):
                p,h=panel(d,views,ideal=True,sync=sync)
                assert np.all(p.warm==0.)
                a,b=[estimate(p,replace(registry(k).tuned(cfg),exact=True)) for k in ('B3nominal','B3fixed')]
                assert np.array_equal(a.z,b.z) and a.ok.all() and b.ok.all()
                err=np.linalg.norm(h.g[:,:2]-a.z[:,:2],axis=-1)*1000
                assert float(err.max())<.1
                rows.append(dict(seed=seed,start=int(d.uid[0]),n=len(d.uid),views=views,
                            sync=sync,valid=int(a.ok.sum()),max_xy_mm=float(err.max()),
                            fixed_equals_nominal=True))
    write_rows(folder/'nominal_clock.csv',rows)
    receipt(folder,'done.json',dict(method='B3nominal',additional_only=True,agrees_with='B3fixed',
          numerical_reads=sum(z['n'] for z in rows),max_mm=max(z['max_xy_mm'] for z in rows),
          validator_tests=int(meta['tests']),source=digest(Path(__file__))))
    return verify_receipt(folder/'done.json')
if __name__=='__main__':
    z=supplement(Path(sys.argv[1]))
    print('Supplementary qualification',z['numerical_reads'],'maximum mm',z['max_mm'])
