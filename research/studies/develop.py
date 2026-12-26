"""Development only. No calibration, test, shift, challenge or mining input in this process."""
from dataclasses import replace
from itertools import product
import time,sys
import numpy as np
from src.acquisition.panel import SEEDS,draws,panel
from src.joint.engine import registry,Reliability,estimate
from src.statistics.paired import Clusters,limits
from .ledger import PLAN,ROOT,Path,now,log,receipt,verify_receipt,check_idx,parse,digest,put,write_rows,yaml,index
from .gates import check_reconstruction

P=PLAN['pilot']


def tune(run):
    verify_receipt(run/'admission/proof.json')
    check_idx(run/'admission_source.json')
    if not parse(run/'admission/gate.json')['G1']:raise ValueError('gate not passed')
    folder=run/'development'
    folder.mkdir(exist_ok=False)
    put(folder/'source.json',index(2))
    record=[];ridge_scores=[];active={};fits={};speed=[];sessions=[]
    assert all(not (run/k).exists() for k in ('phase2','phase3','phase4'))
    for seed in SEEDS:
        t=time.perf_counter()
        fit=panel(draws(2,'fit',201,seed,P['fit']))
        p,h=panel(draws(2,'dev',202,seed,P['dev']))
        for role,obs in [('fit',fit[0]),('dev',p)]:
            sessions.append(dict(seed=seed,role=role,first=obs.session[0],last=obs.session[-1],n=len(obs.session)))
        np.savez(folder/f'features_{seed}.npz',session=fit[0].session,observed=fit[0].u,features=fit[0].feature,
                 valid=fit[0].valid,clean=fit[1].uv)
        p.save(folder/f'dev_{seed}.npz')
        np.savez(folder/f'dev_truth_{seed}.npz',**h.arrays())
        for ridge in P['ridge_candidates']:
            model=Reliability.fit([fit],ridge)
            fits[seed,ridge]=model
            ridge_scores.append(dict(seed=seed,ridge=ridge,dev_pixel_nll2=model.dev_loss(p,h)))
        del fit
        active[seed]=(p,h)
        log(run,f'fit/dev only {seed}: {time.perf_counter()-t:.2f}s')
    write_rows(folder/'features.csv',ridge_scores)
    write_rows(folder/'roles.csv',sessions)
    best=min(P['ridge_candidates'],key=lambda r:(np.mean([k['dev_pixel_nll2'] for k in ridge_scores if k['ridge']==r]),r))
    models={s:fits[s,best] for s in SEEDS}
    for seed in SEEDS:
        p,h=active[seed]
        small=p.subset(slice(P['cases_per_root_speed']))
        for name in ['B3matched','Ours']:
            a=registry(name)
            for k in range(4):
                pred=estimate(small,a,models[seed])
                speed.append(dict(seed=seed,method=name,replay=k,batch=len(small.session),
                                  per_unit_s=pred.timing['total_s']/len(small.session),**pred.timing))
    write_rows(folder/'throughput.csv',speed)
    time_per=float(np.quantile([s['per_unit_s'] for s in speed if s['replay']>0],.95))
    budget=None
    for j,num in enumerate(P['core_per_seed_options']):
        est=[2.*3.*f*num*time_per for f in P['conservative_equivalent_full_fits_per_root_unit']]
        if max(est)<P['timing_budget_phase_s'] or j==len(P['core_per_seed_options'])-1:
            small,ab,shift=P['fixed_budget_per_seed_options'][j]
            cases,rep=P['mc_per_seed'][j]
            budget=dict(core=num,cal=P['min_cal_per_seed'],ablation=ab,factor=small,shift=shift,
                        mc_cases=cases,mc_resamples=rep,hard=max(1000,num//2),bootstrap=PLAN['bootstrap'],
                        dev_p95_seconds_per_ball=time_per,rough_solve_seconds_with_margin=est)
            break
    log(run,f'dev pilot {time_per*1.e3:.4f} ms/ball effective P95; budget {budget}')
    pairs={};opts=[]
    for cap,hub,prof in product(P['caps'],P['loss_huber'],P['failure_profiles']):
        setting=dict(cap=int(cap),huber=float(hub),rms=float(prof[0]),pivot=float(prof[1]))
        opts.append(setting)
        values=[]
        for seed in SEEDS:
            p,h=active[seed]
            rows=[]
            for method in ('B3matched','Ours'):
                pred=estimate(p,registry(method).tuned(setting),models[seed])
                loss=np.abs(pred.d[:,0]-h.g[:,15])*1000
                rows.append((pred.ok,loss,pred.stats[:,7]))
            mask=rows[0][0]&rows[1][0]
            if not mask.any():raise RuntimeError('No paired dev outcomes')
            for name,(ok,loss,it) in zip(('B3matched','Ours'),rows):
                p95=float(np.quantile(loss[mask],.95))
                failure=1.-ok.mean()
                val=p95+250.*failure+.2*np.median(it[mask])
                values.append(val)
                record.append(dict(seed=seed,method=name,**setting,paired=mask.sum(),failure=failure,
                                   edge_p95=p95,median_iterations=np.median(it[mask]),criterion=val))
            pairs[len(opts)-1,seed]=mask,rows[1][1],rows[0][1]
        setting['score']=float(np.mean(values))
        if len(opts)%3==0:log(run,f'development grid {len(opts)}/18')
    write_rows(folder/'search.csv',record)
    winner=min(range(len(opts)),key=lambda k:(opts[k]['score'],opts[k]['cap'],opts[k]['huber'],opts[k]['rms']))
    shared={k:v for k,v in opts[winner].items() if k!='score'}
    mask,a,b=(np.concatenate(x) for x in zip(*(pairs[winner,s] for s in SEEDS)))
    B=Clusters(np.repeat(SEEDS,P['dev']),seed=3492271,B=PLAN['bootstrap'])
    x,u=B.sample(a,mask)
    y,v=B.sample(b,mask)
    dev_se=float(np.std((x-y)[u&v],ddof=1))
    power=dict(dev_bootstrap_se_mm=dev_se,valid_pairs=int(mask.sum()),
               normal_approx_mde_80_mm=2.8016*dev_se*np.sqrt(P['dev']/budget['core']),
               normal_approx_half_width_mm=1.96*dev_se*np.sqrt(P['dev']/budget['core']))
    put(folder/'grid.json',opts)
    locked=dict(version='v1',timestamp_utc=now(),seeds=list(SEEDS),selected_by='dev shared average over roots and solvers',
                protocol_sha=digest(ROOT/'protocols/design.yaml'),ids=sessions,proposal_comparisons='same grid',
                chosen={'Ours':shared,'B3':dict(shared)},ridge=float(best),models={str(s):models[s].as_dict() for s in SEEDS},
                budget=budget,power=power,search_digest=digest(folder/'search.csv'))
    # Store plain Python scalar values.
    import json
    from .ledger import convert
    locked=json.loads(json.dumps(locked,default=convert,allow_nan=False))
    text=yaml.safe_dump(locked,sort_keys=True,allow_unicode=True)
    (folder/'frozen_thresholds.yaml').write_text(text,encoding='utf8')
    lab=ROOT/'protocols/frozen_thresholds.yaml'
    if not lab.exists():
        with lab.open('x',encoding='utf8') as f:f.write(text)
    else:
        ref=yaml.safe_load(lab.read_text(encoding='utf8'))
        if ref['chosen']!=locked['chosen'] or ref['models']!=locked['models']:raise RuntimeError('Replay differs from frozen model')
    check_reconstruction(PLAN['gate']['per_seed'],folder,locked)
    # Also check the actual selected mapping on ideal point exposures and finite shutter windows.
    post=[]
    for seed in SEEDS:
        d=draws(2,'gate',120,seed,PLAN['gate']['per_seed'])
        for integ in (False,True):
            for m in [2,3,4]:
                p,h=panel(d,m,ideal=True,integrated=integ)
                a=estimate(p,registry('Ours').tuned(shared),models[seed])
                e=np.linalg.norm(a.z[:,:2]-h.g[:,:2],axis=1)*1000.
                post.append(dict(seed=seed,integrated=integ,views=m,n=len(e),failed=(~a.ok).sum(),max_mm=e.max()))
    write_rows(folder/'postmapping.csv',post)
    # The fitted bias is a stochastic detector component. "Detector off" matches the known zero bias;
    # finite-shutter runs with the learned map left active are a separate mismatch diagnostic.
    assert all(x['failed']==0 and x['max_mm']<.1 for x in post if not x['integrated'])
    receipt(folder,'dev_complete.json',dict(frozen_sha=digest(folder/'frozen_thresholds.yaml')))
    log(run,f'dev sealed {shared} ridge {best}; power {power}; active learned finite exposure max {max(x["max_mm"] for x in post):.6g} mm')
    return locked


if __name__=='__main__':tune(Path(sys.argv[1]))
