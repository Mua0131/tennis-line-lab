"""Frozen physical solver, nested labelling budgets. One-way mining -> fit -> cal -> test."""
import sys,os
from pathlib import Path
from .p4prepare import *
from .p3run import load_score
from .ledger import checks
from src.inference.conformal import calibrate,develop


def batch(run,home,cfg,seed,stage,domain,fits,locks,tiny=0):
    dest=record_folder(home,stage,domain,seed)
    if (dest/'done.json').exists():
        verify_receipt(dest/'done.json')
        return
    role=ROLE4[domain] if stage=='sealed' else stage
    if tiny:role='gate'
    idx=(430+DOMAINS4.index(domain)) if stage=='sealed' else (415 if stage=='dev' else 420)
    n=tiny or (P[stage] if stage!='sealed' else cfg['budget']['hard' if domain=='Hard' else 'core'])
    d,codes,k=source(seed,role,idx,n,HARD if domain=='Hard' else REF,anchor=domain=='Anchor')
    p,h=panel(d,**k)
    store_data(dest,p,h,dict(phase=4,seed=seed,role=role,batch=idx,stage=stage,domain=domain,
                       models=digest(home/'models/models.json'),cal=digest(home/'cal_lock.json') if locks else 'not_applicable'))
    np.savez(dest/'private/strata.npz',cells=codes)
    del h,p,d
    obs=Public.read(dest/'public/obs.npz')
    perf={}
    o=selected(cfg,'Ours')
    for i,(name,m) in enumerate(fits[str(seed)].items()):
        perf[name]=infer(dest/'predictions'/(name+'.npz'),obs,o,Reliability.load(m),seed,locks[name] if locks else None)
        if not tiny and i%10==9:log(run,f'P4 predictions sealed: {stage} {domain} {seed} {i+1}/{len(fits[str(seed)])}')
    score_methods(dest,list(fits[str(seed)]),seed,perf)
    # Recomputed controls have to match byte for byte, including covariance and calls.
    for name in fits[str(seed)]:
        if name.startswith('NoUpdate_'):
            base='Base_'+name.split('_')[1]+'_0'
            for suffix in ['.npz','.cov.npz']+(['.sets.npz'] if locks else []):
                assert digest(dest/'predictions'/(name+suffix))==digest(dest/'predictions'/(base+suffix))
            assert digest(dest/'scores'/(name+'.npz'))==digest(dest/'scores'/(base+'.npz'))
    log(run,f'P4 all methods scored {stage} {domain} {seed} n={n}')


def threshold(run,home,cfg,stage,fits,tiny=0):
    file=home/(stage+'_lock.json')
    if file.exists():
        y=parse(file)
        for f,h in y['sources'].items():assert digest(home/f)==h
        return y['thresholds']
    out={} if stage=='dev' else parse(home/'dev_lock.json')['thresholds']
    sources={}
    for seed in SEEDS:
        batch(run,home,cfg,seed,stage,'Reference',fits,None,tiny)
        for name in fits[str(seed)]:
            path=record_folder(home,stage,'Reference',seed)/'scores'/(name+'.npz')
            y=read_np(path)
            sources[path.relative_to(home).as_posix()]=digest(path)
            if name not in out:out[name]={}
            if stage=='dev':
                out[name][str(seed)]=dict(dev=develop(y))
            else:out[name][str(seed)]['cal']=calibrate(y)
    put(file,dict(thresholds=out,sources=sources,at=now(),weights=digest(home/'models/models.json')))
    log(run,'P4 '+stage+' locked '+digest(file))
    return out


def sequence(run,home,tiny=0):
    cfg=frozen(run)
    decision=diagnostic(home,run,cfg,tiny)
    if decision['network']:
        log(run,'P4 controlled signal present. Additional unpooled network comparison required.')
    targets=mining(run,home,cfg,tiny)
    collect(run,home,cfg,targets,tiny)
    fits=fit_models(run,home,cfg,tiny)
    threshold(run,home,cfg,'dev',fits,tiny)
    locks=threshold(run,home,cfg,'cal',fits,tiny)
    modelhash=digest(home/'models/models.json')
    calhash=digest(home/'cal_lock.json')
    for domain in DOMAINS4:
        for seed in SEEDS:
            assert calhash==digest(home/'cal_lock.json') and modelhash==digest(home/'models/models.json')
            batch(run,home,cfg,seed,'sealed',domain,fits,locks,tiny)
    if not tiny:check_idx(home/'numerical_code.json')
    hashes={p.relative_to(home).as_posix():digest(p) for p in home.rglob('done.json')}
    put(home/'numeric.json',dict(completed=now(),models=modelhash,dev=digest(home/'dev_lock.json'),
                                 cal=calhash,receipts=hashes,network=decision['network']))
    log(run,'P4 raw runs complete')


def study(run,resume=False):
    home=run/'phase4'
    check_idx(run/'phase3/numerical_code.json')
    prior=run/'phase3/audit/verification.json'
    if not parse(prior)['verified'] or not (run/'phase3/report/Phase3.pdf').exists():raise RuntimeError('P3 not complete')
    phase_lock(run,4,prior,require_new=not resume)
    check_idx(home/'numerical_code.json')
    if (home/'numeric.json').exists():return
    if not (run/'checks/p4_admission/results.json').exists():checks(run,'p4_admission')
    sequence(run,home)


if __name__=='__main__':
    run=Path(sys.argv[1])
    if sys.argv[2]=='probe':sequence(run,Path(sys.argv[3]),80)
    elif sys.argv[2]=='run':study(run,'--resume' in sys.argv)
    else:raise ValueError()
