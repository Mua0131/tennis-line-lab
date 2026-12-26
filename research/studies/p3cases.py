"""Sealed post-hoc diagnostics and read-only replay. NEVER import in learning."""
from pathlib import Path
import sys
from dataclasses import replace
import numpy as np
from src.joint.engine import ERROR
from src.joint.dynamics import common
from src.inference.conformal import policy
from src.statistics.paired import NA
from .p3run import DOMAINS,record_folder,load_score
from .records import *
NAMES=('invalid','edge','confident_wrong')
ORDER=('clock','camera','centroid','combined','incoming')


def ranked(home,stage):
    locks=parse(home/('dev_lock.json' if stage=='dev' else 'cal_lock.json'))['thresholds']
    rows=[];counts=[]
    for domain in DOMAINS:
        x=load_score(home,stage,domain)
        act,half,_=policy(x,'sigma' if stage=='dev' else 'cp',locks)
        valid=x['eligible']
        score=np.where(valid,np.abs(x['actual'])/np.maximum(1.e-12,half),0.)
        wrong=valid&x['sign_error']&(act!=0)
        counts.append(dict(domain=domain,n=len(act),invalid=int((~valid).sum()),
                           valid=int(valid.sum()),confident_wrong=int(wrong.sum()),automatic=int((act!=0).sum())))
        for k in range(len(valid)):
            rows.append(dict(domain=domain,seed=int(x['root'][k]),id=int(x['id'][k]),status=ERROR[int(x['code'][k])] if not x['ok'][k] else
                    ('ok' if valid[k] else 'invalid_covariance'),invalid=not valid[k],
                    edge=x['edge'][k] if valid[k] else NA,confident_wrong=wrong[k],auto_call={0:'REVIEW',1:'IN',-1:'OUT'}[int(act[k])],
                    confidence=score[k] if valid[k] else NA,half_width=half[k] if valid[k] else NA,
                    estimate=x['actual'][k] if valid[k] else NA,reference=x['truth'][k],sigma=x['sigma'][k] if valid[k] else NA,
                    visibility=x['visibility'][k],ray_angle=x['angle'][k],speed=x['incoming_speed'][k]))
    out=[]
    for scope,pool in [('full',rows),('ID',[z for z in rows if z['domain']=='ID'])]:
        for label in NAMES:
            if label=='invalid':candidates=[z for z in pool if z['invalid']]
            elif label=='edge':candidates=[z for z in pool if not z['invalid']]
            else:candidates=[z for z in pool if z['confident_wrong']]
            col='confidence' if label=='confident_wrong' else 'edge'
            candidates.sort(key=lambda z:(0 if z['invalid'] else -z[col],z['id']))
            for i,z in enumerate(candidates[:PLAN['p3']['top']],1):
                out.append(dict(scope=scope,ranking=label,rank=i,candidates=len(candidates),**z))
    return out,counts


def replay(p,h,original,o,m):
    assert len(p.session)==1
    attempt=estimate(p,o,m)
    for k,x in attempt.arrays().items():
        if not np.array_equal(original.arrays()[k],x):raise ValueError('Prediction replay disagreement '+k)
    true=1000.*h.g[0,15]
    ideal_uv=np.where(p.valid[...,None],h.uv,0.)
    interventions={'clock':(replace_time(p,h),replace(o,exact=True)),
                   'camera':(replace(p,camera=h.camera),o),
                   'centroid':(replace(p,u=ideal_uv),replace(o,bias=False)),
                   'combined':(replace(replace_time(p,h),u=ideal_uv,camera=h.camera),replace(o,bias=False,exact=True))}
    trial={}
    for key,(pp,mo) in interventions.items():
        a=estimate(pp,mo,m)
        trial[key]=abs(1000.*a.d[0,0]-true) if a.ok[0] else NA
        trial[key+'_code']=int(a.code[0])
    trial['incoming']=abs(1000.*(common(h.g[0,:9])-p.line[0])-true)
    value={k:trial[k] for k in ORDER[:3] if trial[k]!=NA}
    trial['best_single']=min(value,key=value.get) if value else 'none'
    trial['first_ms']=h.g[0,2]*1000.
    trial['duration_ms']=h.g[0,9]*1000.
    trial['replayed']=True
    trial['local_rms_px']=original.stats[0,1] if original.ok[0] else NA
    trial['estimated_t_ms']=original.z[0,2]*1000. if original.ok[0] else NA
    return trial


def trace(p,h,a):
    rows=[]
    for c in range(p.valid.shape[1]):
        for k in range(p.valid.shape[2]):
            t=h.t[0,c,k]
            v=p.valid[0,c,k]
            D=a.diagnostics[0,c,k]
            use=D[6]>0 and a.ok[0]
            rows.append(dict(id=int(p.session[0]),view=c,frame=k,time_from_touch_ms=1000*(t-h.g[0,2]),
              exposure_ms=1000*p.width[0,c],visible=int(v),u=p.u[0,c,k,0] if v else NA,v=p.u[0,c,k,1] if v else NA,
              blur=p.feature[0,c,k,2] if v else NA,time_tag_ms=p.time[0,c,k]*1.e3,
              warm_minus_true_ms=1000.*(p.time[0,c,k]+p.warm[0,c].mean()-t),
              fitted_minus_true_ms=1000.*(p.time[0,c,k]+a.dt[0,c]-t) if a.ok[0] else NA,
              residual_x=D[2] if use else NA,residual_y=D[3] if use else NA,residual_px=np.hypot(D[2],D[3]) if use else NA,
              norm=D[4] if use else NA,huber=D[5] if use else NA,segment=int(D[6]) if use else NA))
    return rows


def cases(run,stage):
    if stage not in ('dev','sealed'):raise ValueError()
    cfg=frozen(run)
    home=run/'phase3'
    out=home/'cases'/stage
    if (out/'complete.json').exists():
        verify_receipt(out/'complete.json');return
    rows,counts=ranked(home,stage)
    unique={}
    for r in rows:
        k=r['domain'],r['seed']
        unique.setdefault(k,set()).add(r['id'])
    trials={};timelines=[]
    for (domain,s),ids in sorted(unique.items()):
        dest=record_folder(home,stage,domain,s)
        verify_receipt(dest/'done.json')
        p=Public.read(dest/'public/obs.npz')
        h=Hidden(**read_np(dest/'private/ref.npz'))
        a=reload_prediction(dest/'predictions/Ours.npz')
        for uid in sorted(ids):
            ix=np.flatnonzero(p.session==uid)
            obs,y,result=p.subset(ix),h.subset(ix),a.subset(ix)
            trials[uid]=replay(obs,y,result,selected(cfg,'Ours'),fitted(cfg,s))
            trials[uid]['source']=dest.relative_to(home).as_posix()
            timelines.extend(trace(obs,y,result))
    for x in rows:x.update(trials[x['id']])
    write_rows(out/'top15.csv',rows)
    write_rows(out/'counts.csv',counts)
    write_rows(out/'timeline.csv',timelines)
    receipt(out,'complete.json',dict(stage=stage,threshold='sigma' if stage=='dev' else 'cp',
                                   distinct=len(trials),timelines=len(timelines),script=digest(Path(__file__))))
    log(run,f'P3-K {stage} replayed {len(trials)} distinct sessions')


if __name__=='__main__':
    for stage in ('dev','sealed'):cases(Path(sys.argv[1]),stage)
