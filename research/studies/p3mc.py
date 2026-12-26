"""Fixed parents with complete resimulation and optimization, not samples from a covariance."""
from pathlib import Path
from dataclasses import replace
import numpy as np
from src.acquisition.panel import SEEDS,draws,panel,Hidden,Public
from src.joint.engine import estimate
from src.inference.propagate import predict_cov,SOURCES,CONTACT_SD,NOMINAL
from src.statistics.paired import Clusters,limits,distribution,rate,NA
from src.statistics.score import calculate
from .ledger import NBOOT,PLAN,log,write_rows,receipt,verify_receipt,put,read_rows
from .records import frozen,selected,fitted,freeze_prediction,reload_prediction,read_np


def reference(parent):
    fixed=parent.subset(slice(None))
    fixed.pix.fill(0.)
    fixed.pose.fill(0.)
    fixed.warm.fill(0.)
    fixed.timing[:,:,3:]=0.
    return fixed


def perturb(parent,random,material,source,reps,ids):
    ix=np.repeat(np.arange(len(parent.uid)),reps)
    d=reference(parent).subset(ix)
    d.uid=ids.copy()
    if source in ('detector','all'):d.pix[:]=random.pix
    if source in ('calibration','all'):d.pose[:]=random.pose
    if source in ('clock','all'):
        d.warm[:]=random.warm;d.timing[:,:,3:]=random.timing[:,:,3:]
    cfg={}
    if source in ('contact','all'):
        q=NOMINAL+material*CONTACT_SD
        cfg=dict(contact=q[:,0]*1.e3,e=q[:,1],mu=q[:,2],shape=q[:,3],slip=q[:,4]*1.e3)
    return d,cfg


def orientation(c):
    lam,V=np.linalg.eigh(c[:2,:2])
    return lam[::-1],np.rad2deg(np.arctan2(V[1,1],V[0,1]))%180.


def case_summary(u,sim,pred,switches,mask_changes,sl,spec):
    v=u['ok'][sl]
    E=np.stack([u[k][sl][v] for k in ('x','y','signed','time_signed')],1)
    if len(E)<2:raise ArithmeticError('Insufficient MC support')
    C=np.cov(E.T)
    la,aa=orientation(C);lb,ab=orientation(pred)
    theta=abs((aa-ab+90.)%180.-90.)
    row=dict(**spec,reps=len(v),valid=int(v.sum()),fail=int((~v).sum()),
             branch_frames=int(switches[sl][v].sum()),branch_changed=int((switches[sl][v]>0).sum()),
             mask_changed=int(mask_changes[sl].sum()),cap=int((u['termination'][sl][v]==1).sum()),
             mean_iters=np.mean(u['iterations'][sl][v]),major_angle_emp=aa,major_angle_pred=ab,axis_disagreement=theta,
             axis_separated=bool(lb[0]>1.2*lb[1] and la[0]>1.2*la[1]),
             lambda1=la[0],lambda2=la[1],prior_lambda1=lb[0],prior_lambda2=lb[1],
             empirical_trace=float(la.sum()),predicted_trace=float(lb.sum()),empirical_xy=C[0,1],predicted_xy=pred[0,1],
             **distribution(u['xy'][sl][v],'xy'),**distribution(u['edge'][sl][v],'edge'),
             **distribution(u['time'][sl][v],'time'),**distribution(u['normal'][sl][v],'normal'))
    for j,key in enumerate(('x','y','d','t')):
        sd=np.sqrt(max(0.,pred[j,j]))
        row.update({key+'_bias':float(E[:,j].mean()),key+'_var':C[j,j],key+'_pred_var':pred[j,j],
                    key+'_sd':np.sqrt(max(0.,C[j,j])),key+'_pred_sd':sd,
                    key+'_ratio':C[j,j]/pred[j,j] if sd>1.e-8 else NA,
                    key+'_std_p95':np.quantile(np.abs(E[:,j]/sd),.95) if sd>1.e-8 else NA})
    sim.append(row)


def mc_seed(run,seed,cfg):
    home=run/'phase3/mc'/str(seed)
    if (home/'done.json').exists():
        verify_receipt(home/'done.json')
        return
    home.mkdir(parents=True,exist_ok=False)
    n=cfg['budget']['mc_cases'];r=cfg['budget']['mc_resamples']
    parent=draws(3,'dev',330,seed,n)
    p,h=panel(reference(parent))
    model=fitted(cfg,seed);method=selected(cfg,'Ours')
    nominal=estimate(p,method,model)
    if not np.all(nominal.ok):raise ValueError('Unsuitable fixed reference')
    cov=predict_cov(p,method,model,nominal)
    freeze_prediction(home/'nominal.npz',nominal,cov)
    p.save(home/'parent.npz')
    np.savez(home/'truth.npz',**h.arrays())
    rows=[]
    assert SOURCES==tuple(PLAN['p3']['mc_sources'])
    from src.acquisition.panel import session_ids
    for offset in range(0,n,4):
        last=min(n,offset+4)
        q=parent.subset(slice(offset,last))
        random=draws(3,'dev',331,seed,len(q.uid)*r,start=offset*r)
        mat=np.concatenate([np.random.default_rng([seed,3,3,331,i,0,9]).normal(size=(r,5)) for i in range(offset,last)])
        for h1,source in enumerate(SOURCES):
            ids=session_ids(3,'dev',332+h1,seed,offset*r,len(q.uid)*r)
            d,kw=perturb(q,random,mat,source,r,ids)
            obs,label=panel(d,**kw)
            file=home/f'{source}_{offset:03d}.npz'
            a=estimate(obs,method,model)
            freeze_prediction(file,a)
            q1=reload_prediction(file)
            u=calculate(obs,label,q1,seed)
            du=np.repeat(nominal.diagnostics[offset:last,...,6],r,axis=0)
            dv=q1.diagnostics[...,6]
            switches=((du>0)&(dv>0)&(du!=dv)).sum((1,2))
            mask_changes=(obs.valid!=np.repeat(p.valid[offset:last],r,axis=0)).any((1,2))
            np.savez(file.with_suffix('.scores.npz'),**u,switches=switches,mask_changes=mask_changes,
                     parents=np.repeat(q.uid,r))
            for i in range(last-offset):
                case_summary(u,rows,cov[source][offset+i],switches,mask_changes,slice(i*r,(i+1)*r),
                             dict(seed=seed,parent=int(q.uid[i]),source=source))
            del a,q1,u,d,obs,label
        log(run,f'MC {seed} completed {last}/{n} fixed parent sessions')
    write_rows(home/'cases.csv',rows)
    receipt(home,'done.json',dict(parents=n,draws_per_source=r,solves=n*r*len(SOURCES)))


def summarize(home):
    cases=[y for seed in SEEDS for y in read_rows(home/str(seed)/'cases.csv')]
    results=[]
    for scope in ['pooled',*map(str,SEEDS)]:
        for source in SOURCES:
            data=[r for r in cases if r['source']==source and (r['seed']==scope or scope=='pooled')]
            def a(k):return np.array([float(r[k]) for r in data])
            B=Clusters(a('seed'),88234,NBOOT)
            N=int(a('reps').sum());n=int(a('valid').sum())
            out=dict(scope=scope,source=source,parents=len(data),n=N,valid=n,failed=N-n,fail_rate=(N-n)/N,
                     branch=int(a('branch_changed').sum()),branch_rate=a('branch_changed').sum()/n,
                     mask_changed=int(a('mask_changed').sum()),cap=int(a('cap').sum()))
            def boot(key,x,mask=None,q=-1.):
                use=x if mask is None else x[mask]
                out[key]=(float(np.mean(use)) if q<0 else float(np.quantile(use,q))) if len(use) else NA
                out[key+'_lo'],out[key+'_hi']=B.ci(x,mask,q)
            for k in ['d_bias','x_bias','y_bias','t_bias','edge_p95','xy_p95','time_p95','normal_p95',
                      'd_std_p95','d_sd','d_pred_sd','x_sd','x_pred_sd']:
                boot(k,a(k))
            boot('case_abs_bias',abs(a('d_bias')))
            boot('failure_fraction',a('fail')/a('reps'))
            boot('branch_fraction',a('branch_changed')/a('valid'))
            mask=np.array([x['axis_separated']=='True' for x in data])
            out['orientable']=int(mask.sum())
            boot('axis_med',a('axis_disagreement'),mask,.5)
            for key,k1,k2 in [('xy','empirical_trace','predicted_trace')]+[(k,k+'_var',k+'_pred_var') for k in ('x','y','d','t')]:
                y0=a(k1);y1=a(k2)
                ka=key+'_ratio'
                out[ka]=y0.sum()/y1.sum()
                u,_=B.sample(y0,None,-1.);v,_=B.sample(y1,None,-1.)
                out[ka+'_lo'],out[ka+'_hi']=limits(u[v>0]/v[v>0])
            results.append(out)
    write_rows(home/'cases.csv',cases)
    write_rows(home/'summary.csv',results)


def run_mc(run):
    cfg=frozen(run)
    home=run/'phase3/mc'
    if (home/'done.json').is_file():
        verify_receipt(home/'done.json')
        return
    for seed in SEEDS:mc_seed(run,seed,cfg)
    summarize(home)
    receipt(home,'done.json',dict(seeds=list(SEEDS),resampling_unit='fixed_parent'))
    log(run,'P3-M fixed-parent full optimization complete')
