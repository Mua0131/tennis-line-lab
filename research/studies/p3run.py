"""P3 dev, calibration, then untouched test. Seeds and cases are disjoint by construction."""
from pathlib import Path
import sys,time,numpy as np
from src.inference.propagate import predict_cov
from src.inference.conformal import develop,calibrate,augmented_scores
from src.inference.release import regions
from src.statistics.score import pooled
from .p3mc import run_mc
from .records import *
from .ledger import checks
DOMAINS=('ID','S1_narrow','S1_three','S1_four','S2_long','S2_offset','S2_jitter','S2_jump','S2_joint',
         'S3_fast','S3_shallow','S3_joint','S4_material','S4_multiple')


def change(d,name):
    u=d.traj
    exp=1.+u[:,7]
    dt=np.where(u[:,8]<.5,-1.,1.)*(.5+.5*u[:,9])
    jump=np.where(u[:,10]<.5,-1.,1.)[:,None,None]
    fast=30.+10.*u[:,4]
    shallow=5.+5.*u[:,5]
    return {'ID':{},'S1_narrow':dict(base=1.),'S1_three':dict(views=3),'S1_four':dict(views=4),
          'S2_long':dict(exp=exp),'S2_offset':dict(residual=dt),'S2_jitter':dict(jitter=.5),
          'S2_jump':dict(jump=jump),'S2_joint':dict(exp=exp,residual=dt,jump=jump,jitter=.5),
          'S3_fast':dict(speed=fast),'S3_shallow':dict(angle=shallow),'S3_joint':dict(speed=fast,angle=shallow),
          'S4_material':dict(contact=6.,slip=3.),'S4_multiple':dict(base=1.,exp=2.,residual=1.,speed=35.)}[name]


def save_finite(file,x):
    if any(not np.isfinite(a).all() for a in x.values()):raise ValueError('Nonfinite payload')
    if file.exists():raise FileExistsError(file)
    np.savez(file,**x)


def store_data(folder,p,h,meta):
    folder.mkdir(parents=True,exist_ok=False)
    for sub in ('public','private','predictions','scores'):(folder/sub).mkdir()
    p.save(folder/'public/obs.npz')
    save_finite(folder/'private/ref.npz',h.arrays())
    put(folder/'input.json',dict(first=p.session[0],last=p.session[-1],n=len(p.session),views=p.valid.shape[1],
                                 pub=digest(folder/'public/obs.npz'),ref=digest(folder/'private/ref.npz'),**meta))


def infer(path,p,o,m,seed,locks=None,need_cov=True):
    """This function deliberately has no handle to restricted ground truth."""
    start=time.perf_counter()
    a=estimate(p,o,m)
    cov=predict_cov(p,o,m,a) if need_cov else None
    if locks is not None:
        save_finite(path.with_suffix('.sets.npz'),regions(a,cov,seed,locks))
    freeze_prediction(path,a,cov)
    return dict(n=len(a.session),est_s=a.timing['total_s'],all_s=time.perf_counter()-start,
                pred_sha=digest(path),schur_max_mm2=cov['schur_error'].max() if need_cov else 0.)


def score_methods(folder,names,seed,performance,need_cov=True):
    put(folder/'sealed.json',dict(at=now(),files=manifest(folder/'predictions'),performance=performance))
    p=Public.read(folder/'public/obs.npz')
    h=Hidden(**read_np(folder/'private/ref.npz'))
    for name in names:
        path=folder/'predictions'/(name+'.npz')
        a=reload_prediction(path)
        y=calculate(p,h,a,seed)
        if need_cov:y=augmented_scores(y,read_np(path.with_suffix('.cov.npz')))
        save_finite(folder/'scores'/(name+'.npz'),y)
    receipt(folder,'done.json',dict(scored_at=now(),performance=performance))


def record_folder(home,stage,domain,seed):return home/'records'/stage/domain/str(seed)


def load_score(home,stage,domain,name='Ours',seeds=SEEDS):
    return pooled([read_np(record_folder(home,stage,domain,s)/'scores'/(name+'.npz')) for s in seeds])


def one(home,cfg,stage,domain,seed,n,locks=None,gate=False):
    role=('test' if domain=='ID' else 'shift') if stage=='sealed' else stage
    if gate:role='gate'
    dest=record_folder(home,stage,domain,seed)
    if (dest/'done.json').exists():
        verify_receipt(dest/'done.json')
        return
    batch=dict(dev=311,cal=340,sealed=350)[stage]+DOMAINS.index(domain)
    d=draws(3,role,batch,seed,n)
    p,h=panel(d,**change(d,domain))
    store_data(dest,p,h,dict(stage=stage,role=role,domain=domain,batch=batch,seed=seed,phase=3))
    del h,p,d
    perf=infer(dest/'predictions/Ours.npz',Public.read(dest/'public/obs.npz'),selected(cfg,'Ours'),fitted(cfg,seed),seed,locks)
    score_methods(dest,['Ours'],seed,perf)


def train_locks(run,home,cfg,stage,tiny=0):
    result={}
    path=home/(stage+'_lock.json')
    if path.exists():
        z=parse(path)
        for name,sha in z['sources'].items():assert digest(home/name)==sha
        return z['thresholds']
    if stage=='cal':result=parse(home/'dev_lock.json')['thresholds']
    sources={}
    for domain in DOMAINS if stage=='dev' else ('ID',):
        n=PLAN['p3']['dev'] if stage=='dev' and domain=='ID' else (96 if stage=='dev' else cfg['budget']['cal'])
        for seed in SEEDS:
            one(home,cfg,stage,domain,seed,tiny or n,gate=bool(tiny))
            rec=record_folder(home,stage,domain,seed)
            src=rec/'scores/Ours.npz'
            sources[src.relative_to(home).as_posix()]=digest(src)
            if domain!='ID':continue  # diagnostic dev challenges never determine thresholds
            y=read_np(src)
            if stage=='dev':result[str(seed)]=dict(dev=develop(y))
            else:result[str(seed)]['cal']=calibrate(y)
    put(path,dict(at=now(),sources=sources,thresholds=result,model=digest(run/'development/frozen_thresholds.yaml')))
    log(run,'P3 '+stage+' frozen '+digest(path))
    return result


def gate3(run):
    home=run/'phase3'
    if (home/'g4.json').exists():return
    count=checks(run,'p3_admission')
    cfg=frozen(run)
    group=[]
    for seed in SEEDS:
        m=fitted(cfg,seed)
        for views in [2,3,4]:
            p,h=panel(draws(3,'gate',305+views,seed,64),views=views)
            o=selected(cfg,'Ours');a=estimate(p,o,m)
            c=predict_cov(p,o,m,a)
            assert c['usable'].all()
            h.g[:]=h.g[::-1].copy()
            aa=estimate(p,o,m)
            cc=predict_cov(p,o,m,aa)
            for k,v in a.arrays().items():assert np.array_equal(v,aa.arrays()[k])
            for k,v in c.items():assert np.array_equal(v,cc[k])
            group.append(dict(seed=seed,views=views,n=len(a.ok),schur_max=c['schur_error'].max(),
                              positive_eig=np.linalg.eigvalsh(c['all'][:,:2,:2]).min()))
    put(home/'g4.json',dict(G4=True,G5=True,pytest=count,records=group,at=now(),source=digest(home/'numerical_code.json')))


def study(run,resume=False):
    home=run/'phase3'
    prior=run/'phase2/audit/verification.json'
    assert parse(prior)['ok'] and (run/'phase2/report/Phase2.pdf').exists()
    check_idx(run/'phase2/numerical_code.json')
    phase_lock(run,3,prior,require_new=not resume)
    check_idx(home/'numerical_code.json')
    if (home/'numeric.json').exists():return
    cfg=frozen(run)
    gate3(run)
    assert parse(home/'g4.json')['G4']
    train_locks(run,home,cfg,'dev')
    run_mc(run)
    lock=train_locks(run,home,cfg,'cal')
    cal_sha=digest(home/'cal_lock.json')
    for domain in DOMAINS:
        for seed in SEEDS:
            assert digest(home/'cal_lock.json')==cal_sha
            n=cfg['budget']['core' if domain=='ID' else 'shift']
            one(home,cfg,'sealed',domain,seed,n,lock)
        log(run,'P3 sealed '+domain)
    check_idx(home/'numerical_code.json')
    put(home/'numeric.json',dict(completed=now(),cal=cal_sha,dev=digest(home/'dev_lock.json'),
                                  files={p.relative_to(home).as_posix():digest(p) for p in home.rglob('done.json')}))


def probe(run,dest):
    cfg=frozen(run);dest.mkdir(parents=True,exist_ok=False)
    train_locks(run,dest,cfg,'dev',24)
    lock=train_locks(run,dest,cfg,'cal',30)
    for name in DOMAINS:
        for seed in SEEDS:one(dest,cfg,'sealed',name,seed,35,lock,gate=True)
    print('P3 gate panel',len(DOMAINS),len(SEEDS),len(list(dest.rglob('done.json'))))


if __name__=='__main__':
    run=Path(sys.argv[1])
    if sys.argv[2]=='probe':probe(run,Path(sys.argv[3]))
    elif sys.argv[2]=='run':study(run,'--resume' in sys.argv)
    else:raise ValueError()
