"""Post-hoc diagnostic after the sealed primary fell short. Never replace, pool with or tune on ID.

Twelve additional, independently seeded pairs per frozen model. No choice of best panel.
The same locked Gaussian priors and the exact same quantile rule are used throughout.
"""
from pathlib import Path
import numpy as np
import sys
from .p3run import store_data,infer,score_methods,record_folder,load_score,calibrate
from .records import *
from .ledger import checks, NBOOT
from src.inference.conformal import interval
from src.statistics.paired import Clusters
REPLICATES=12


def diagnostic(run):
    home=run/'phase3'
    out=home/'rank_check'
    out.mkdir(parents=True,exist_ok=False)
    cfg=frozen(run)
    meta=dict(repeats=REPLICATES,when=now(),source=digest(Path(__file__)),frozen=digest(run/'development/frozen_thresholds.yaml'),
              main=digest(home/'audit/verification.json'),post_hoc=True,targets=[90,95],
              methods=['MahalanobisCP','EdgeCP'],conclusion='diagnostic only; do not modify primary estimates or estimators')
    put(out/'design.json',meta)
    check_idx(home/'numerical_code.json')
    rows=[]
    ids=set()
    for repeat in range(REPLICATES):
        for seed in SEEDS:
            model=fitted(cfg,seed)
            name='pair'+str(repeat)
            for role in ('cal','test'):
                panel_id=400+repeat
                obs,y=panel(draws(3,role,panel_id,seed,cfg['budget']['cal' if role=='cal' else 'core']))
                uid=obs.session.copy()
                assert not ids.intersection(uid)
                ids.update(uid)
                dest=record_folder(out,role,name,seed)
                store_data(dest,obs,y,dict(phase=3,stage=role,role=role,domain=name,seed=seed,batch=panel_id))
                del obs,y
                if role=='test':
                    lock=parse(record_folder(out,'cal',name,seed)/'calibrated.json')
                else:lock=None
                perf=infer(dest/'predictions/Ours.npz',Public.read(dest/'public/obs.npz'),
                           selected(cfg,'Ours'),model,seed,lock)
                score_methods(dest,['Ours'],seed,perf)
                x=read_np(dest/'scores/Ours.npz')
                if role=='cal':
                    dev=parse(home/'dev_lock.json')['thresholds'][str(seed)]['dev']
                    put(dest/'calibrated.json',{str(seed):dict(dev=dev,cal=calibrate(x))})
                    continue
                for name0 in meta['methods']:
                    for t in meta['targets']:
                        b,h,size=interval(x,name0,t,lock)
                        keep=x['eligible']
                        rows.append(dict(repetition=repeat,seed=seed,method=name0,t=t,hit=int(h[keep].sum()),
                            valid=int(keep.sum()),n=len(h),coverage=h[keep].mean(),size=size[b].mean(),
                            **{'cal_'+k:v for k,v in lock[str(seed)]['cal'][str(t)][name0].items()}))
                verify_receipt(dest/'done.json')
        log(run,f'G4 secondary follow-up {repeat+1}/{REPLICATES}')
    result=[]
    for j,method in enumerate(meta['methods']):
        for t in meta['targets']:
            d=[r for r in rows if r['method']==method and r['t']==t]
            roots=np.array([r['seed'] for r in d])
            cov=np.array([r['coverage'] for r in d])
            boot=Clusters(roots,8198+t,NBOOT)
            lo,hi=boot.ci(cov,q=-1.)
            result.append(dict(method=method,nominal=t,units=len(d),n=sum(z['n'] for z in d),valid=sum(z['valid'] for z in d),
                               hit=sum(z['hit'] for z in d),coverage=cov.mean(),coverage_lo=lo,coverage_hi=hi,
                               min_pair=cov.min(),max_pair=cov.max(),pair_sd=cov.std(ddof=1),below=int((cov<t/100.).sum())))
    write_rows(out/'repetitions.csv',rows)
    write_rows(out/'results.csv',result)
    assert digest(Path(__file__))==meta['source']
    receipt(out,'check.json',dict(disjoint_unique=len(ids),completed=now()))
    log(run,'G4 diagnostic completed, main panels untouched')


if __name__=='__main__':diagnostic(Path(sys.argv[1]))
