"""Check the compressed GitHub edition in place using only Python's standard library."""
from pathlib import Path,PurePosixPath
import csv,hashlib,json,sys,re
from urllib.parse import unquote,urlsplit
ROOT=Path(__file__).resolve().parents[1]

def need(cond,msg):
    if not cond:raise RuntimeError('Verification failed: '+str(msg))

def pathsafe(rel):
    k=PurePosixPath(rel)
    need(rel and not k.is_absolute() and '..' not in k.parts and ':' not in rel and '\\' not in rel,rel)
    f=ROOT/rel
    need(f.resolve().is_relative_to(ROOT) and f.is_file() and (f.stat().st_size>0 or f.name=='__init__.py'),rel)
    return f

def h(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def obj(p):return json.loads(pathsafe(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with pathsafe(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def single(data,**values):
    a=[r for r in data if all(r[k]==str(v) for k,v in values.items())]
    need(len(a)==1,values)
    return a[0]
def check():
    registry=ROOT/'package.sha256.json'
    if registry.exists():
        records=obj(registry.name)
        for rel,d in records.items():need(h(pathsafe(rel))==d,rel)
        print('Release checksums:',len(records))
    record=obj('results/verification.json')
    index=pathsafe('results/artifact_index.json')
    need(record['verified'] and h(index)==record['index_sha256'],'audit index')
    original=obj('results/artifact_index.json')
    e=record['evidence']
    need(all(e['gates']['gates'].values()) and e['finite_values'] and not e['missing_required_files'],'audit')
    for k,v in original['sources'].items():need(h(pathsafe(k))==v,k)
    t=0
    for f in (ROOT/'results').rglob('*'):
        if not f.is_file():continue
        name=f.relative_to(ROOT/'results').as_posix()
        if name in original['files']:
            need(h(f)==original['files'][name],name)
            t+=1
    for k,v in original['files'].items():
        if k.startswith('handoff/ue_pilot/'):
            need(h(pathsafe(k.removeprefix('handoff/')))==v,k)
        if k.startswith('docs/'):need(h(pathsafe(k))==v,k)
    need(h(pathsafe('EXPERIMENTS_REPORT.pdf'))==original['files']['overview/COMPLETE.pdf'],'book')
    need(h(pathsafe('protocols/frozen_thresholds.yaml'))==original['files']['development/frozen_thresholds.yaml'],'protocol')
    print('Verified inputs:',len(original['sources']),'published indexed results:',t)
    for name in ['README.md','EXPERIMENTS_REPORT.md','RESEARCH_PROGRESS.md','docs/read_results.md']:
        links=re.findall(r'\]\(([^()\r\n]+?)\)',pathsafe(name).read_text(encoding='utf8'))
        for x in links:
            ref=urlsplit(x)
            if ref.scheme or not ref.path:continue
            p=(pathsafe(name).parent/unquote(ref.path)).resolve()
            need(p.is_relative_to(ROOT) and p.exists(),(name,x))
    p=single(rows('evidence/p1/midterm.csv'),score='main_120_1_3_index')
    a=single(rows('results/phase2/tables/paired.csv'),condition='C_window_warm',treatment='Ours',reference='B3matched')
    b=single(rows('results/phase3/tables/policy.csv'),domain='ID',policy='cp')
    pairs=rows('results/phase4/tables/pairs.csv')
    c=single(pairs,domain='Hard',treatment='Targeted',reference='Random',primary='True')
    need(int(b['auto'])+int(b['manual'])==int(b['n']),'selective decisions')
    need(abs(float(b['risk'])-int(b['wrong'])/int(b['auto']))<1e-12,'conditional risk')
    print('P1 one-frame median shift at 120 fps, mm:',p['D_median'])
    print('P2 paired edge P95 difference, mm:',a['edge_p95_diff'])
    print('P3 wrong/auto/total:',b['wrong'],b['auto'],b['n'])
    print('P4 hard-panel P95 difference vs random, mm:',c['edge_p95_diff'])
    if (ROOT/'results/replay_comparison.json').is_file():
        v=obj('results/replay_comparison.json')
        need(v['passed'] and v['run_sha256'][0]==h(ROOT/'results/verification.json'),'replay')
        need(v['run_sha256'][1]==h(pathsafe('results/replay_verification.json')),'replay evidence')
        print('Independent rerun: matched NPZ',v['identical_npz'])
    print('PASS. This verifies the compact edition. A full rerun reconstructs raw observations and labels.')
if __name__=='__main__':check()
