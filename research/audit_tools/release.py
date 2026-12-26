"""Assemble a publication tree using an explicit allowlist and a sealed research run."""
import hashlib,json,os,shutil,sys,zipfile,re,argparse
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
run=root/'runs/p234_v1'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,body):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=body:raise ValueError('Refusing to change published file '+str(p))
    else:
        with p.open('xb') as g:g.write(body)

def present():
    index=read(run/'artifact_index.json')
    cert=read(run/'verification.json')
    assert cert['verified'] and cert['index_sha256']==sha(run/'artifact_index.json')
    for rel,digest in index['sources'].items():assert sha(root/rel)==digest,rel
    assert sha(root/'protocols/frozen_thresholds.yaml')==sha(run/'development/frozen_thresholds.yaml')
    overview=run/'overview'
    allowed={'admission/gate.json','admission/jacobians.json','development/grid.json',
             'phase2/cells.json','phase2/observability/summary.json','phase3/g4.json',
             'phase3/rank_check/design.json','phase4/models/arms.json','phase4/models/models.json',
             'phase4/mining/probabilities.json','phase4/direction/done.json',
             'checks/validation/done.json','phase4/posthoc/done.json','handoff/ue_verified.json'}
    for name in ['phase2','phase3','phase4']:
        for tail in ['audit/verification.json','tables/statistics.json','numerical_code.json','start.json','numeric.json']:
            allowed.add(name+'/'+tail)
    for name in ['phase3','phase4']:
        for tail in ['cal_lock.json','dev_lock.json']:allowed.add(name+'/'+tail)
    for rel,digest in index['files'].items():
        if rel.startswith('docs/'):
            source=root/rel
            save(source,(run/rel).read_bytes())
            assert sha(source)==digest,rel
            continue
        if rel=='overview/COMPLETE.pdf':
            target=root/'EXPERIMENTS_REPORT.pdf'
        elif rel.startswith('handoff/ue_pilot/'):
            target=root/rel.removeprefix('handoff/')
        elif rel.startswith('overview/') or '/report/' in rel or rel in allowed or rel.endswith('.csv'):
            target=root/'results'/rel
        else:continue
        assert sha(run/rel)==digest
        save(target,(run/rel).read_bytes())
    assert all((root/'results'/k).exists() for k in allowed)
    for name in ['verification.json','artifact_index.json']:save(root/'results'/name,(run/name).read_bytes())
    md=(overview/'EXPERIMENTS_REPORT.md').read_text(encoding='utf8').replace('](figures/','](results/overview/figures/')
    a,body=md.split('\n',1)
    nav='\n\n[78 页合订版](EXPERIMENTS_REPORT.pdf) · [12 页总述](results/overview/EXPERIMENTS_REPORT.pdf) · [阶段 2](results/phase2/report/Phase2.pdf) · [阶段 3](results/phase3/report/Phase3.pdf) · [阶段 4](results/phase4/report/Phase4.pdf) · [代码与复现](README.md)\n'
    ext="""
### 阅读材料与数据

- [开发版案例](results/phase3/cases/dev/report/Phase3_Dev.pdf)和[封存版案例](results/phase3/cases/sealed/report/Phase3_Sealed.pdf)分别列出无解、边缘误差与高置信误判。详细数据见各自目录下的 top15.csv 和 timeline.csv。
- 按阶段查看[重建](results/phase2/tables/)、[区间与判罚](results/phase3/tables/)、[采样对比](results/phase4/tables/)原表。每一阶段的 report/tables 目录同时提供 Markdown 与 booktabs 版本。
- 公开资料采用 results 目录放置随附结果。原始运行路径保留在 D 盘本地，复现时会另建 runs 目录。原始逐帧数组由脚本重建。
- [UE 渲染清单](docs/ue_hard_sample_manifest.md)、[实拍检查表](docs/real_capture_checklist.md)、[外部数据转换](docs/data_bridge.md)和[运行核验记录](results/verification.json)。
"""
    save(root/'EXPERIMENTS_REPORT.md',(a+nav+body+ext).encode())
    print('Verified reader copies ready',len(list((root/'results').rglob('*'))))

def release_set():
    d=read(root/'results/artifact_index.json')
    selected=set(d['sources'])
    selected.update(['.gitignore','README.md','EXPERIMENTS_REPORT.md','EXPERIMENTS_REPORT.pdf',
                     'RESEARCH_PROGRESS.md','run.ps1','audit_tools/check_package.py','audit_tools/compare_replay.py',
                     'audit_tools/release.py','audit_tools/check_tex.py'])
    for folder in ['results','ue_pilot','docs']:
        selected.update(p.relative_to(root).as_posix() for p in (root/folder).rglob('*')
            if p.is_file() and p.suffix in ['.json','.md','.csv','.tex','.png','.svg','.pdf','.html'])
    for k in selected:
        p=root/k
        if not p.is_file() or (not p.stat().st_size and p.name!='__init__.py'):raise ValueError(k)
        if p.suffix.lower() not in {'.py','.ps1','.md','.json','.csv','.yaml','.toml','.tex','.svg',
                                   '.png','.pdf','.cjs','.css','.html','.lock','.txt',''}:raise ValueError(k)
        if set(p.parts)&{'private','__pycache__','node_modules','.git','runs','.work'}:raise ValueError(k)
    return sorted(selected)

def build(target,archive=None):
    if target.exists():raise FileExistsError('Use a new directory: '+str(target))
    source=release_set()
    for key in source:save(target/key,(root/key).read_bytes())
    save(target/'.gitattributes',b'* -text\n')
    source=sorted(source+['.gitattributes'])
    record={k:sha(target/k) for k in source}
    text=json.dumps(record,indent=2,ensure_ascii=False,sort_keys=True)+'\n'
    save(target/'package.sha256.json',text.encode())
    if archive:
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for k in sorted(source+['package.sha256.json']):
                entry=zipfile.ZipInfo('TennisLab/'+k,(2026,12,26,0,0,0))
                entry.compress_type=zipfile.ZIP_DEFLATED
                entry.external_attr=(0o100644<<16)
                z.writestr(entry,(target/k).read_bytes())
        with zipfile.ZipFile(archive) as z:
            assert not z.testzip()
            for k,v in record.items():assert hashlib.sha256(z.read('TennisLab/'+k)).hexdigest()==v
        print('Archive:',archive.name,archive.stat().st_size,sha(archive))
    print('Files',len(source)+1,'bytes',sum((target/k).stat().st_size for k in source))

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--target',type=Path);args.add_argument('--zip',type=Path)
    a=args.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    if a.target:build(a.target,a.zip)
    else:present()
