"""Read-only branch audit on P4 after fitting, calibration and all evaluations are sealed."""
import sys
from pathlib import Path
import numpy as np
from src.joint.engine import prepare
from src.joint.initialize import bearing,arc_fit
from src.joint.dynamics import CD
from src.statistics.paired import rate,distribution
from .p4design import DOMAINS4,BITS
from .p3run import record_folder
from .records import *


def run_audit(run):
    home=run/'phase4';out=home/'posthoc'
    assert parse(home/'audit/verification.json')['verified']
    models=parse(home/'models/models.json')
    name=parse(home/'tables/statistics.json')['primary']['Targeted']
    records=[];counts=[];summary=[]
    o=selected(frozen(run),'Ours')
    for dom in DOMAINS4:
        cells=[]
        for seed in SEEDS:
            s=record_folder(home,'sealed',dom,seed)
            scores=read_np(s/'scores'/(name+'.npz'))
            idx=np.flatnonzero(~scores['ok'])
            c=read_np(s/'private/strata.npz')['cells']
            if dom!='Anchor':
                cells.extend([(int(v),bool(j),int(z)) for v,j,z in zip(c,scores['ok'],scores['code'])])
            if len(idx)==0:continue
            m=Reliability.load(models[str(seed)][name])
            p=Public.read(s/'public/obs.npz').subset(idx)
            h=Hidden(**read_np(s/'private/ref.npz')).subset(idx)
            actual=estimate(p,o,m)
            assert np.array_equal(actual.code,scores['code'][idx])
            _,times,y,L,prior=prepare(p,o,m)
            exact=replace_time(p,h)
            roles={'time':(exact,replace(o,exact=True)),'pose':(replace(p,camera=h.camera),o),
                   'pixels':(replace(p,u=np.where(p.valid[...,None],h.uv,0.)),replace(o,bias=False)),
                   'joint':(replace(exact,camera=h.camera,u=np.where(p.valid[...,None],h.uv,0.)),replace(o,exact=True,bias=False))}
            trial={k:estimate(pp,opt,m) for k,(pp,opt) in roles.items()}
            for j,row in enumerate(idx):
                mask=p.valid[j]&(times[j]<=-.028)
                fit,ok=arc_fit(bearing(p.camera[j],y[j],p.valid[j]),p.valid[j],times[j],-.028,-1,CD,False,5)
                step=('too_few' if mask.sum()<5 else 'arc_or_root' if not ok else 'time_outside'
                        if abs(fit[2])>.075 else 'wrong_direction' if fit[5]>-.15 else 'later')
                assert (step!='later')==(scores['code'][row]==1)
                fields=dict(seed=seed,domain=dom,id=p.session[j],code=int(scores['code'][row]),step=step,
                      pre_measurements=int(mask.sum()),first_valid=bool(ok),stratum=int(c[row]))
                for key,a in trial.items():
                    fields[key+'_valid']=int(a.ok[j])
                    fields[key+'_edge']=abs(a.d[j,0]-h.g[j,15])*1.e3 if a.ok[j] else 'NA'
                records.append(fields)
        for narrow in (0,1):
            for offset in (0,1):
                q=[v for v in cells if BITS[v[0],5]==narrow and BITS[v[0],3]==offset]
                if not q:continue
                n=len(q)
                counts.append(dict(domain=dom,narrow=narrow,offset=offset,n=n,pre_init=sum(v[2]==1 for v in q),
                                   **rate(sum(not v[1] for v in q),n,'invalid')))
        for step in ['all','pre_init','too_few','arc_or_root','time_outside','wrong_direction','later']:
            rows=[q for q in records if q['domain']==dom and
                  (step=='all' or (step=='pre_init' and q['code']==1) or step==q['step'])]
            if not rows:continue
            u=dict(domain=dom,stage=step,n=len(rows),min_measurements=min(q['pre_measurements'] for q in rows))
            for k in ['time','pose','pixels','joint']:
                e=[q[k+'_edge'] for q in rows if q[k+'_valid']]
                u.update(rate(len(e),len(rows),k+'_recovered'))
                u.update(distribution(e,k+'_edge'))
            summary.append(u)
    for tag,x in [('replays',records),('groups',counts),('summary',summary)]:write_rows(out/(tag+'.csv'),x)
    receipt(out,'done.json',dict(method=name,script=digest(Path(__file__)),diagnostic_only=True))
    log(run,f'P4 branch audit on {len(records)} unsuccessful sessions')


if __name__=='__main__':run_audit(Path(sys.argv[1]))
