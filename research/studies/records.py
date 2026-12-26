"""Public prediction is frozen and re-opened before accessing any restricted labels."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import os,hashlib,sys,time,json
from src.acquisition.panel import SEEDS,ROLES,Public,Hidden,draws,panel,replace_time
from src.joint.engine import registry,estimate,Result,Reliability
from src.statistics.score import calculate
from .ledger import (ROOT,PLAN,yaml,parse,put,now,log,index,check_idx,write_rows,read_rows,
                     manifest,digest,receipt,verify_receipt)


def frozen(run):
    file=run/'development/frozen_thresholds.yaml'
    if digest(file)!=parse(run/'development/dev_complete.json')['frozen_sha']:raise ValueError('Invalid model lock')
    return yaml.safe_load(file.read_text(encoding='utf8'))


def selected(cfg,name,**kwargs):
    spec=registry(name)
    return replace(spec.tuned(cfg['chosen']['B3' if spec.graph else 'Ours']),**kwargs)


def fitted(cfg,seed):
    return Reliability.load(cfg['models'][str(seed)])


def read_np(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def freeze_prediction(path,a,extra=None):
    if path.exists():raise FileExistsError(path)
    a.save(path)
    files={path.name:digest(path)}
    if extra is not None:
        file=path.with_suffix('.cov.npz')
        for k,v in extra.items():
            if not np.isfinite(v).all():raise ValueError(f'nonfinite covariance {k}')
        np.savez(file,**extra)
        files[file.name]=digest(file)
    put(path.with_suffix('.sealed.json'),dict(sha=files,created_utc=now()))
    return files


def reload_prediction(path):
    seal=path.with_suffix('.sealed.json')
    files=parse(seal)['sha']
    for k,h in files.items():
        if digest(path.parent/k)!=h:raise ValueError('corrupt prediction')
    return Result.read(path)


def block(run,c,seed):
    return run/'phase2/records'/c.key/str(seed)


def scorepath(run,c,seed,name):
    return block(run,c,seed)/'scores'/(name+'.npz')


def prepare_pair(d,c):
    args=c.kwargs.copy()
    mode=args.pop('isolate',None)
    if mode=='integral':
        # Keep point-exposure localization noise and its measured proxies fixed.
        p,h=panel(d,**args)
        ref,r=panel(d,exp=0.)
        mask=ref.valid&p.valid
        y=ref.u+(h.uv-r.uv)
        y[~mask]=0.
        p=replace(p,u=y,valid=mask,feature=np.where(mask[...,None],ref.feature,0.))
    elif mode=='noise':
        # Keep instantaneous latent centers, use only the localization consequences of blur.
        p,h=panel(d,**args)
        ref,r=panel(d,exp=0.)
        mask=p.valid&ref.valid
        y=p.u+(r.uv-h.uv)
        y[~mask]=0.
        p=replace(p,u=y,width=ref.width,valid=mask,feature=np.where(mask[...,None],p.feature,0.))
        h.uv=r.uv
    else:p,h=panel(d,**args)
    return p,h


def method2(cfg,c,name):
    return selected(cfg,name,past=c.task=='past',exact=bool(c.kwargs.get('known',False)))


def generate_one(run,c,seed,d,cfg):
    location=block(run,c,seed)
    if (location/'done.json').exists():
        return verify_receipt(location/'done.json')['performance']
    location.mkdir(parents=True,exist_ok=False)
    for sub in ['public','predictions','private','scores']:(location/sub).mkdir()
    p,h=prepare_pair(d,c)
    p.save(location/'public/observations.npz')
    np.savez(location/'private/labels.npz',**h.arrays())
    info=dict(seed=seed,**c.record(),start_id=p.session[0],end_id=p.session[-1],n=len(p.session),
              public=digest(location/'public/observations.npz'),private=digest(location/'private/labels.npz'))
    put(location/'input.json',info)
    # An oracle-feature upper reference is physically separate and is never passed to ordinary methods.
    if 'IdealFeature' in c.methods:
        replace(p,feature=h.ideal_feature).save(location/'private/oracle_proxy.npz')
    del p,h
    perf=[]
    pub=Public.read(location/'public/observations.npz')
    model=fitted(cfg,seed)
    for name in c.methods:
        mode=method2(cfg,c,name)
        obs=Public.read(location/'private/oracle_proxy.npz') if mode.oracle else pub
        a=estimate(obs,mode,model)
        freeze_prediction(location/'predictions'/(name+'.npz'),a)
        perf.append(dict(name=name,n=len(a.session),**a.timing))
        del a
    put(location/'sealed.json',dict(time=now(),files=manifest(location/'predictions')))
    # Truth is rejoined only after all methods have sealed their estimates.
    truth=Hidden(**read_np(location/'private/labels.npz'))
    for name in c.methods:
        a=reload_prediction(location/'predictions'/(name+'.npz'))
        scores=calculate(pub,truth,a,seed)
        if not all(np.isfinite(v).all() for v in scores.values()):raise ArithmeticError('scores')
        np.savez(scorepath(run,c,seed,name),**scores)
    receipt(location,'done.json',dict(performance=perf,scored_utc=now()))
    return perf


def phase_lock(run,phase,prior,require_new=True):
    folder=run/f'phase{phase}'
    source=folder/'numerical_code.json'
    if folder.exists() and not require_new:
        check_idx(source)
        return
    folder.mkdir(parents=True,exist_ok=False)
    put(source,index(phase))
    put(folder/'start.json',dict(started_at=now(),lock=digest(source),prerequisite=digest(prior),
                                 threshold_hash=digest(run/'development/frozen_thresholds.yaml')))
    log(run,f'P{phase} locked; numerical capture begins')
