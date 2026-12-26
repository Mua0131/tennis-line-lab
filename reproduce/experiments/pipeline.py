"""Fail-closed runner. A gate certificate belongs to a specific snapshot and new run directory."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
import psutil

from src.config import ROOT,load,suite
from src.contracts.io import dump
from .storage import digest,manifest,verify,source_index,parse,now,platform_info


@contextmanager
def stage(root,name):
    tic = time.perf_counter()
    record = dict(start_utc=now(),stage=name,status='running')
    f = root/'log'/(name+'.json')
    if f.exists():
        raise FileExistsError(f)
    dump(f,record)
    print(now(),name,'started',flush=True)
    try:
        yield record
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc())
        raise
    else:
        record['status']='passed'
    finally:
        info = psutil.Process().memory_info()
        record.update(end_utc=now(),elapsed_s=time.perf_counter()-tic,
                      process_peak_working_set_bytes=getattr(info,'peak_wset',None))
        dump(f,record)
        print(now(),name,record['status'],round(record['elapsed_s'],2),'s',flush=True)


def child(root,label,args):
    cmd = [sys.executable,'-B','-u',*map(str,args)]
    peak = 0
    with (root/'log'/(label+'.txt')).open('w',encoding='utf8') as fh:
        proc = subprocess.Popen(cmd,stdout=fh,stderr=subprocess.STDOUT,cwd=ROOT)
        monitor = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                try:
                    usage = monitor.memory_info()
                    peak = max(peak,getattr(usage,'peak_wset',usage.rss))
                except psutil.Error:
                    pass
                time.sleep(.3)
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    dump(root/'log'/(label+'_process.json'),dict(exit=proc.returncode,peak_bytes=peak,argv=cmd[3:]))
    if proc.returncode!=0:
        raise RuntimeError('See '+str(root/'log'/(label+'.txt')))
    return peak


def gate(root,cfg):
    root.mkdir(exist_ok=False,parents=True)
    (root/'log').mkdir()
    snapshot = root/'snapshot'
    index = source_index()
    for rel,h in index.items():
        dest = snapshot/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/rel,dest)
        assert digest(dest)==h
    dump(root/'source.sha256.json',index)
    dump(root/'resolved.json',cfg)
    dump(root/'environment.json',platform_info())
    with stage(root,'01_units') as rec:
        tmp = ROOT/'.work'/'temp'/('unit_'+root.name+'_'+str(time.time_ns()))
        xml = root/'log/tests.xml'
        rec['child_peak_bytes'] = child(root,'pytest',['-m','pytest','-q','--tb=short','--basetemp',tmp,'--junitxml',xml])
        tests = list(ET.parse(xml).iter('testcase'))
        assert len(tests)>=55 and not any(t.findall('failure') or t.findall('error') or t.findall('skipped') for t in tests)
        rec['passed'] = len(tests)
    with stage(root,'02_sanity') as rec:
        from .sanity import run
        summary = run(root/'gate',cfg)
        assert summary['accepted'] and summary['matched_valid']==summary['matched_reads']
        rec['results']=summary
    if source_index()!=index:
        raise ValueError('Study source changed during gate')
    proof = dict(accepted_at_utc=now(),source=index,unit_count=len(tests),artifacts=manifest(root/'gate'),
                 unit_xml_sha=digest(xml),config_sha=digest(root/'resolved.json'))
    dump(root/'accepted.json',proof)
    print('GATE PASSED',root,flush=True)


def require_gate(root,cfg):
    proof = parse(root/'accepted.json')
    if any((root/p).exists() for p in ('private','input','predictions','scored','tables','complete.json')):
        raise RuntimeError('Refusing to overwrite or reopen an existing study; use a new ID')
    if source_index()!=proof['source'] or manifest(root/'snapshot')!=proof['source']:
        raise RuntimeError('Source changed. Run a new gate.')
    if parse(root/'resolved.json')!=cfg or proof['config_sha']!=digest(root/'resolved.json'):
        raise RuntimeError('Run configuration changed')
    verify(root/'gate',proof['artifacts'])
    summary = parse(root/'gate/sanity.json')
    if (not summary['accepted'] or summary['matched_reads']!=summary['matched_valid']
        or not summary['per_field_max']['max_xy_mm']<cfg['acceptance']['ideal_max_xy_mm_strictly_below']
        or proof['unit_count']<55 or proof['unit_xml_sha']!=digest(root/'log/tests.xml')):
        raise RuntimeError('Incomplete numerical gate')
    for name in ['01_units','02_sanity']:
        if parse(root/'log'/(name+'.json'))['status']!='passed':
            raise RuntimeError('Missing evidence for '+name)
    if parse(root/'environment.json')['deps']!=platform_info()['deps']:
        raise RuntimeError('Dependency versions changed')
    return proof


def study(root,cfg):
    from . import prepare,scoring,summarize
    proof = require_gate(root,cfg)
    with stage(root,'03_generate') as rec:
        rec['gate_sha256'] = digest(root/'accepted.json')
        keys = suite(cfg,'test')
        assert len(keys)==6000 and all(k.role=='test' for k in keys)
        assert not ({k.ids(cfg)['session_id'] for k in keys} &
                    {k.ids(cfg)['session_id'] for k in suite(cfg,'gate')})
        rec['counts'] = prepare.build(root,cfg,keys)
        assert rec['counts']['method_cells']==360
    with stage(root,'04_infer') as rec:
        verify(root/'input',parse(root/'input.sha256.json'))
        rec['child_peak_bytes'] = child(root,'inference',['-m','experiments.infer',root/'input',root/'predictions'])
        verify(root/'input',parse(root/'input.sha256.json'))
        dump(root/'predictions.sha256.json',manifest(root/'predictions'))
        rec['predictions_manifest_sha256'] = digest(root/'predictions.sha256.json')
    with stage(root,'05_score') as rec:
        rec['prediction_manifest_sha256'] = digest(root/'predictions.sha256.json')
        rec['counts'] = scoring.run(root)
    with stage(root,'06_aggregate') as rec:
        rec['counts'] = summarize.run(root,cfg)
    if proof['source']!=source_index():
        raise RuntimeError('Source changed during study')
    indexes = {name:digest(root/(name+'.sha256.json')) for name in ('input','private','predictions','scored','tables')}
    dump(root/'complete.json',dict(completed_utc=now(),accepted_sha=digest(root/'accepted.json'),
         numerical_results=indexes,run_id=root.name))
    print('PHASE 1 NUMERICAL RECORDS COMPLETE',root,flush=True)


def main():
    p = ArgumentParser()
    p.add_argument('action',choices=['gate','study','all'])
    p.add_argument('run_id')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,48}',args.run_id):
        p.error('Use a new alphanumeric run name')
    root = ROOT/'runs'/args.run_id
    cfg = load()
    if args.action in ('gate','all'):
        gate(root,cfg)
    if args.action in ('study','all'):
        study(root,cfg)


if __name__=='__main__':
    main()
