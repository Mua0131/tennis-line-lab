"""P4 only reads fixed development models from the previous work; never private P2/P3 cases."""
from pathlib import Path
import time
from dataclasses import replace
from .p4design import *
from .p3run import store_data,record_folder,infer,score_methods
from .records import *
from .ledger import NBOOT
from src.statistics.paired import Clusters,NA
from src.statistics.score import summary,calls
from src.acquisition.public import Public


def diagnostic(home,run,cfg,tiny=0):
    dest=home/'direction'
    if (dest/'done.json').exists():return verify_receipt(dest/'done.json')
    rows=[]
    for seed in SEEDS:
        path=dest/str(seed)
        role='gate' if tiny else 'dev'
        d,cells,k=source(seed,role,416,tiny or P['dev'])
        p,h=panel(d,**k)
        store_data(path,p,h,dict(phase=4,role=role,seed=seed,batch=416))
        m=fitted(cfg,seed);o=selected(cfg,'Ours')
        exact=replace(replace_time(p,h),camera=h.camera.copy())
        oracle=replace(exact,u=np.where(p.valid[...,None],h.uv,0.))
        no=replace(o,exact=True,clock=False,camera=False,bias=False)
        outcome={}
        for condition,obs,method in [('nominal',p,o),('controlled',exact,no),('clean',oracle,no)]:
            a=estimate(obs,method,m)
            file=path/'predictions'/(condition+'.npz')
            freeze_prediction(file,a)
            q=calculate(p,h,reload_prediction(file),seed)
            speed=np.linalg.norm(h.g[:,3:5],axis=1)
            along=(q['x']*h.g[:,3]+q['y']*h.g[:,4])/speed
            np.savez(path/'scores'/(condition+'.npz'),**q,along=along)
            for name,mask in [('all',np.ones(len(cells),bool)),('below30',h.g[:,19]<30.),('at_least30',h.g[:,19]>=30.)]:
                keep=a.ok&mask
                count=int(keep.sum())
                if not count:raise RuntimeError('No dev observations')
                B=Clusters(np.full(mask.sum(),seed),seed+4050,NBOOT if not tiny else 30)
                for axis,value in [('signed_normal',q['x']),('incoming_direction',along)]:
                    lo,hi=B.ci(value[mask],keep[mask],-1.,.99)
                    rows.append(dict(seed=seed,condition=condition,group=name,axis=axis,n=int(mask.sum()),valid=count,
                                    mean=value[keep].mean(),lo=lo,hi=hi,median=np.median(value[keep]),
                                    max_abs=np.max(np.abs(value[keep])),p95=np.quantile(np.abs(value[keep]),.95)))
    gate={}
    for group in ('all','below30','at_least30'):
        for axis in ['signed_normal','incoming_direction']:
            part=[y for y in rows if y['group']==group and y['axis']==axis and y['condition']=='controlled']
            assert len(part)==3
            floor=PLAN['p3']['directional_floor_mm']
            meets=any(all(direction*v['mean']>floor and v['lo']*v['hi']>0 for v in part) for direction in (-1,1))
            gate[group+'_'+axis]=bool(meets)
    write_rows(dest/'by_seed.csv',rows)
    receipt(dest,'done.json',dict(tests=gate,network=any(gate.values()),control_n_per_root=tiny or P['dev']))
    log(run,'P4 directional diagnostic '+str(gate))
    return parse(dest/'done.json')


def mining(run,home,cfg,tiny=0):
    path=home/'mining'
    if (path/'complete.json').exists():
        verify_receipt(path/'complete.json')
        return parse(path/'probabilities.json')
    rows=[];costs=[];summ=[];distributions={};metrics=[];per_session=[]
    for seed in SEEDS:
        role='gate' if tiny else 'mine'
        folder=path/str(seed)
        begin=time.perf_counter()
        d,cells,kw=source(seed,role,400,tiny or P['mine'])
        p,h=panel(d,**kw)
        generation=time.perf_counter()-begin
        store_data(folder,p,h,dict(phase=4,role=role,batch=400,seed=seed))
        np.savez(folder/'private/strata.npz',cells=cells)
        m=fitted(cfg,seed)
        del h
        perf={}
        for method in MINE:
            perf[method]=infer(folder/'predictions'/(method+'.npz'),p,selected(cfg,method),m,seed,need_cov=False)
        score_methods(folder,MINE,seed,perf,need_cov=False)
        out={}
        for method in MINE:
            v=read_np(folder/'scores'/(method+'.npz'))
            out[method]=(~v['ok'])|v['sign_error']
            summ.append(summary(v,dict(seed=seed,method=method,fail_or_wrong=int(out[method].sum()))))
            metrics.extend(calls(v,dict(seed=seed,method=method)))
        q,groups=allocation(cells,out['Ours'])
        distributions[str(seed)]=q.tolist()
        for y in groups:
            mm=cells==y['h']
            y.update({k:int(z[mm].sum()) for k,z in out.items()})
            rows.append(dict(seed=seed,**y))
        for j,uid in enumerate(p.session):
            per_session.append(dict(id=uid,seed=seed,cell=LABELS[cells[j]],distance=v['truth'][j],
                    speed=v['incoming_speed'][j],measured_blur=v['blur'][j],exposure_ms=kw['exp'][j],
                    offset_frames=kw['residual'][j],gap_ms=kw['gap1'][j],ray_deg=v['angle'][j],
                    visibility=v['visibility'][j],**{k:int(z[j]) for k,z in out.items()}))
        costs.append(dict(seed=seed,n=len(cells),synthesis_s=generation,solver_s=sum(y['est_s'] for y in perf.values()),
                          elapsed_s=time.perf_counter()-begin,labels=len(cells),new_unique_parents=len(cells)))
        log(run,f'P4 mine {seed} {int(out["Ours"].sum())}/{len(cells)} failures or wrong calls')
    put(path/'probabilities.json',distributions)
    for k,v in dict(cells=rows,costs=costs,summary=summ,decisions=metrics,sessions=per_session).items():write_rows(path/(k+'.csv'),v)
    receipt(path,'complete.json',dict(when=now(),model=digest(run/'development/frozen_thresholds.yaml')))
    return distributions


def collect(run,home,cfg,distributions,tiny=0):
    part=home/'labelled'
    if (part/'complete.json').exists():
        verify_receipt(part/'complete.json')
        return
    base,k=budget(tiny)
    costs=[];alloc=[]
    for seed in SEEDS:
        for j,name in enumerate(['Base',*EXTRA]):
            started=time.perf_counter()
            n=base[-1] if not j else k[-1]
            role='gate' if tiny else 'fit'
            prob=np.array(distributions[str(seed)]) if name=='Targeted' else REF
            d,codes,kw=source(seed,role,410+j,n,prob,name=='Stratified')
            p,h=panel(d,**kw)
            accepted=usable(p)
            elapsed=time.perf_counter()-started
            folder=part/name/str(seed)
            store_data(folder,p,h,dict(phase=4,seed=seed,role=role,batch=410+j,method=name))
            np.savez(folder/'private/index.npz',accepted=accepted,cells=codes)
            for limit in (base if name=='Base' else k):
                valid=accepted[:limit]
                costs.append(dict(seed=seed,method=name,attempts=limit,labels=int(valid.sum()),excluded=int((~valid).sum()),
                  rate=valid.mean(),visible_frames=p.valid[:limit][valid].sum(),session_ess=valid.sum(),
                  mean_gap_ms=kw['gap1'][:limit].mean(),mean_speed=kw['speed'][:limit].mean(),exposure_ms=kw['exp'][:limit].mean(),
                  full_batch_seconds=elapsed,full_n=n))
                for cell,label in enumerate(LABELS):
                    m=codes[:limit]==cell
                    alloc.append(dict(seed=seed,method=name,attempts=limit,cell=label,count=m.sum(),accepted=int((valid&m).sum())))
    write_rows(part/'costs.csv',costs)
    write_rows(part/'allocation.csv',alloc)
    receipt(part,'complete.json',dict(mining=digest(home/'mining/probabilities.json')))


def planned(home,tiny=0):
    base,extra=budget(tiny)
    plan=plans(base,extra)
    stats=read_rows(home/'labelled/costs.csv')
    A={(int(x['seed']),x['method'],int(x['attempts'])):int(x['labels']) for x in stats}
    companion=[]
    for row in plan:
        k=row['method']
        if k=='NoUpdate':continue
        e=dict(row,comparison='effective')
        if k in EXTRA:
            j=e['new']
            if any(A[s,k,j]!=min(A[s,m,j] for m in EXTRA) for s in SEEDS):e['name']='E_'+e['name']
        companion.append(e)
    seen={}
    for row in plan+companion:seen.setdefault(row['name'],row)
    return plan+companion,list(seen.values()),A


def fit_models(run,home,cfg,tiny=0):
    dest=home/'models'
    if (dest/'done.json').exists():
        verify_receipt(dest/'done.json')
        return parse(dest/'models.json')
    plan,unique,A=planned(home,tiny)
    costs=[];fits={};fitsets=[]
    for seed in SEEDS:
        model={}
        data={}
        for k in ['Base',*EXTRA]:
            p=home/'labelled'/k/str(seed)
            data[k]=(Public.read(p/'public/obs.npz'),Hidden(**read_np(p/'private/ref.npz')),
                     read_np(p/'private/index.npz')['accepted'])
        part={}
        for row in unique:
            n=row['base'];j=row['new'];method=row['method'];name=row['name']
            started=time.perf_counter()
            def sample(k,limit,cap=None):
                pp,hh,good=data[k]
                use=np.flatnonzero(good[:limit])
                if cap is not None:use=use[:cap]
                return pp.subset(use),hh.subset(use)
            sets=[sample('Base',n)]
            base_m=len(sets[0][0].session)
            if method in EXTRA:
                cap=min(A[seed,k,j] for k in EXTRA) if name.startswith('E_') else None
                sets.append(sample(method,j,cap))
            ids=np.concatenate([x[0].session for x in sets])
            assert len(np.unique(ids))==len(ids)
            if method=='NoUpdate':
                fit=Reliability.load(model[f'Base_{n}_0'])
            else:fit=Reliability.fit(sets,cfg['ridge'])
            model[name]=fit.as_dict()
            elapsed=time.perf_counter()-started
            part[name]=ids
            collection=method if method in EXTRA else 'Targeted' if method=='NoUpdate' else 'Base'
            cost=A[seed,collection,j] if j else 0
            costs.append(dict(seed=seed,name=name,method=method,base=n,base_kept=base_m,new=j,accepted_extra=cost,
                              used_extra=len(ids)-base_m,total_used=len(ids),session_ess=len(ids),consumed_labels=base_m+cost,
                              training_s=elapsed,frames_used=sum(int(x[0].valid.sum()) for x in sets),ridge=cfg['ridge']))
        assert all(model[z['name']]==model['Base_'+str(z['base'])+'_0'] for z in unique if z['method']=='NoUpdate')
        dest.mkdir(exist_ok=True,parents=True)
        np.savez(dest/f'fit_ids_{seed}.npz',**part)
        fits[str(seed)]=model
        del data
        log(run,f'P4 {seed} {len(model)} fits and controls frozen')
    put(dest/'models.json',fits)
    write_rows(dest/'fit_costs.csv',costs)
    write_rows(dest/'plan.csv',plan)
    put(dest/'arms.json',unique)
    receipt(dest,'done.json',dict(when=now(),labelled=digest(home/'labelled/complete.json')))
    return fits
