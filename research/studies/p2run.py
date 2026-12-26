"""Run all P2 cells. Scores and graphical tables never feed back to estimation."""
import os,sys,platform,time,subprocess
from pathlib import Path
import numpy as np
from .p2matrix import design,CLASSIC
from .records import (frozen,check_idx,phase_lock,put,now,verify_receipt,SEEDS,draws,generate_one,block,log,
                     write_rows,receipt,digest,parse,read_rows,prepare_pair,ROOT,estimate,fitted,method2,
                     reload_prediction,read_np,manifest,Public)
from .ledger import PLAN
from experiments.storage import platform_info


def study(run,resume=False):
    r=run/'phase2'
    cfg=frozen(run)
    dev=run/'development'
    verify_receipt(dev/'dev_complete.json')
    check_idx(dev/'source.json')
    gate=parse(run/'admission/gate.json')
    assert all(gate['G'+str(k)] for k in [0,1,2,3,5])
    post=read_rows(dev/'postmapping.csv')
    assert all(float(t['max_mm'])<.1 and int(t['failed'])==0 for t in post)
    if (r/'numeric.json').exists():raise FileExistsError(r)
    phase_lock(run,2,dev/'dev_complete.json',not resume)
    cells=design(cfg['budget'])
    if not (r/'cells.json').exists():
        put(r/'cells.json',[c.record() for c in cells])
        import numba,llvmlite
        env=platform_info()
        env.update(numba=numba.__version__,llvmlite=llvmlite.__version__,parallel_threads=numba.get_num_threads())
        put(r/'environment.json',env)
    assert parse(r/'cells.json')==[c.record() for c in cells]
    perf=[];part=[];pre=None;d=None
    for seed in SEEDS:
        for i,c in enumerate(cells,1):
            key=(seed,c.batch,c.role,c.n)
            if pre!=key:
                d=draws(2,c.role,c.batch,seed,c.n)
                pre=key
            loc=block(run,c,seed)
            t=time.perf_counter()
            metrics=generate_one(run,c,seed,d,cfg)
            part.append(dict(seed=seed,condition=c.key,panel=c.batch,start=int(d.uid[0]),end=int(d.uid[-1]),
                            n=c.n,methods=len(metrics),sha=digest(loc/'done.json')))
            for row in metrics:perf.append(dict(condition=c.key,seed=seed,**row))
            if i<=5 or i%12==0 or i==len(cells):
                log(run,f'P2 / {seed} / {i} of {len(cells)} / {c.key} / {time.perf_counter()-t:.2f}s')
    write_rows(r/'performance.csv',perf)
    write_rows(r/'sessions.csv',part)
    check_idx(r/'numerical_code.json')
    put(r/'numeric.json',dict(completed=now(),scores=sum(c.n*len(c.methods) for c in cells)*3,conditions=len(cells),
        file_receipts=len(part),sessions_hash=digest(r/'sessions.csv'),cells_hash=digest(r/'cells.json')))
    log(run,'P2 all conditions and predictions sealed')


def bench(run):
    r=run/'phase2'
    assert (r/'numeric.json').exists()
    (r/'benchmark').mkdir(exist_ok=True)
    entries=[]
    for m in CLASSIC:
        f=r/'benchmark'/(m+'.json')
        if not f.exists():
            subprocess.run([sys.executable,'-B','-m','studies.p2bench',str(run.resolve()),m],check=True,cwd=ROOT)
        entries.append(parse(f))
        log(run,'warm/cold timing recorded '+m)
    write_rows(r/'latency.csv',entries)


def probe(run,out):
    """Before opening a test panel, run *every* intervention on small GATE-only fixtures."""
    cfg=frozen(run)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,c in enumerate(design(cfg['budget'],tiny=6)):
        d=draws(2,'gate',c.batch,SEEDS[0],6)
        p,h=prepare_pair(d,c)
        assert np.isfinite(h.g).all() and p.u.shape[1]==c.kwargs.get('views',2)
        if i<5 or c.group in ('A','B','X') or i%40==0:
            perf=generate_one(out,c,SEEDS[0],d,cfg)
            assert len(perf)==len(c.methods)
        rows.append(dict(key=c.key,role=c.role,n=c.n,valid_observations=p.valid.sum()))
    write_rows(out/'smoke.csv',rows)
    print('gate-only P2 matrix smoke',len(rows))


if __name__=='__main__':
    run=Path(sys.argv[1]);action=sys.argv[2]
    if action=='probe':probe(run,Path(sys.argv[3]))
    elif action=='run':study(run,'--resume' in sys.argv)
    elif action=='bench':bench(run)
    else:raise ValueError(action)
