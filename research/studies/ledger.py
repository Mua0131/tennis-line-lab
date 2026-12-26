"""Run-local, immutable scientific records. The display layer is kept separate."""
from pathlib import Path
import os,sys,io,csv,hashlib,json,platform,subprocess,datetime
import numpy as np
import yaml
from src.config import ROOT
from experiments.storage import digest,manifest,parse,now
from src.acquisition.panel import SEEDS
PLAN=yaml.safe_load((ROOT/'protocols/design.yaml').read_text(encoding='utf8'))
assert list(SEEDS)==PLAN['seeds'] and __debug__
NBOOT=int(PLAN['bootstrap'])


def convert(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return o.as_posix()
    raise TypeError(str(type(o)))


def put(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    body=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=convert,sort_keys=True)
    with path.open('x',encoding='utf8') as f:f.write(body+'\n')


def write_rows(path,data):
    path=Path(path)
    if not data:raise ValueError(f'No rows for {path}')
    keys=list(dict.fromkeys(k for row in data for k in row))
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,restval='NA')
        w.writeheader()
        for row in data:
            for k,v in row.items():
                if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)):
                    raise ValueError((path,k,v))
            w.writerow(row)


def read_rows(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def index(phase):
    dirs=['src/joint','src/physics','src/simulation','src/acquisition','src/camera','src/statistics',
          'src/contracts','experiments','configs','protocols/p0']
    if phase>=3:dirs.append('src/inference')
    fs=[ROOT/'protocols/design.yaml',ROOT/'protocols/preanalysis.md',ROOT/'requirements.lock',ROOT/'src/config.py']
    for d in dirs:
        fs.extend(p for p in (ROOT/d).rglob('*') if p.suffix in ('.py','.yaml','.csv','.json') and p.is_file())
    for p in (ROOT/'studies').glob('*.py'):
        if p.stem.startswith('p4') and phase<4:continue
        if p.stem.startswith('p3') and phase<3:continue
        fs.append(p)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(set(fs))}


def check_idx(path):
    record=parse(path)
    for k,h in record.items():
        if digest(ROOT/k)!=h:raise RuntimeError(f'Frozen code changed: {k}')


def receipt(folder,name,extra=None):
    file=folder/name
    records=manifest(folder)
    put(file,dict(verified_at=now(),files=records,**(extra or {})))
    return digest(file)


def verify_receipt(file):
    d=parse(file)
    for k,h in d['files'].items():
        if digest(file.parent/k)!=h:raise ValueError('Receipt mismatch: '+k)
    return d


def log(run,msg):
    s=now()+' '+msg
    print(s,flush=True)
    with (run/'timeline.log').open('a',encoding='utf8') as f:f.write(s+'\n')


def checks(run,part):
    import xml.etree.ElementTree as ET
    sub=run/'checks'/part
    sub.mkdir(parents=True,exist_ok=False)
    xml=sub/'pytest.xml'
    args=[sys.executable,'-B','-m','pytest','-q','--disable-warnings','--junitxml',str(xml)]
    p=subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
    (sub/'pytest.log').write_text(p.stdout,encoding='utf8')
    if p.returncode:raise RuntimeError(p.stdout[-1300:])
    attrs=ET.parse(xml).find('.//testsuite').attrib
    assert all(int(attrs[k])==0 for k in ('failed' if 'failed' in attrs else 'failures','errors','skipped'))
    put(sub/'results.json',attrs)
    log(run,f'{part} pytest {attrs["tests"]} passed')
    return int(attrs['tests'])
