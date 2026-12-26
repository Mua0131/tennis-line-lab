"""Development-only profile costs, data rank versus prior, and 60-second clock controls."""
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from .ledger import log,write_rows,SEEDS,parse,put,PLAN
from .records import frozen,fitted,selected
from src.acquisition.panel import Public
from src.joint.engine import estimate,curvature
from src.statistics.paired import Clusters,distribution


def profile(run):
    cfg=frozen(run)
    folder=run/'phase2/observability'
    folder.mkdir(exist_ok=False)
    data=[];profiles=[];pulses=[]
    for s in SEEDS:
        p=Public.read(run/'development'/f'dev_{s}.npz').subset(slice(0,192))
        m=fitted(cfg,s);o=selected(cfg,'Ours')
        a=estimate(p,o,m)
        H,D,L=curvature(p,o,m,a)
        for i in np.flatnonzero(a.ok):
            # Condition on fixed camera poses first, then compare rank with nuisance blocks.
            J=np.zeros((2,25,2,30))
            for c in range(2):
                d=D[i,c,:,9:].reshape(25,2,20)
                J[c,:,:,:9]=d[:,:,:9]
                if c:J[c,:,:,9]=d[:,:,9]*.0005
                J[c,:,:,10+10*c:20+10*c]=d[:,:,10:]
            A=L[i,...,[0,1,1,2]].transpose(1,2,0).reshape(2,25,2,2)
            J=((A@J)*np.sqrt(D[i,:,:,5])[:,:,None,None]).reshape(-1,30)
            q=np.linalg.svd(J[:,:10],compute_uv=False)
            z=np.linalg.svd(J,compute_uv=False)
            g=np.linalg.eigvalsh(H[i])
            rank=int(np.sum(z>z[0]*1.e-8))
            qrank=int(np.sum(q>q[0]*1.e-8))
            cond=float(q[0]/q[-1]) if qrank==10 else 'NA'
            sd=1.e3*np.sqrt(np.linalg.solve(H[i],np.eye(30)[:,9])[9])*.0005
            data.append(dict(seed=s,id=p.session[i],fixed_pose_rank=qrank,pose_free_rank=rank,
                             fixed_pose_condition=cond,post_condition=np.sqrt(g[-1]/g[0]),
                             clock_posterior_ms=sd,clock_prior_ms=.5,s1=z[0],s30=z[-1]))
        small=p.subset(slice(20))
        for offset in (-8.3333333,-4.,-2.,-1.,-.5,-.25,0.,.25,.5,1.,2.,4.,8.3333333):
            time=small.time.copy()
            time[:,1]+=offset*.001
            obs=replace(small,time=time)
            b=estimate(obs,replace(o,clock=False),m)
            for i,id0 in enumerate(small.session):
                profiles.append(dict(seed=s,id=id0,offset_ms=offset,code=b.code[i],cost=b.stats[i,6],
                    cost_with_clock_prior=b.stats[i,6]+(offset/.5)**2,edge_mm=b.d[i,0]*1000 if b.ok[i] else 'NA'))
        # Two 24-pulse bursts with independent readout noise at 0 and 60 seconds.
        # Additional engineering control, never supplied to the main test solver.
        rng=np.random.default_rng([s,2,3,290,6])
        e=rng.normal(0.,np.sqrt(6.),size=(1000,2,24)).mean(axis=-1)
        for ppm in (0,-10,10,-50,50):
            end=60.*ppm*.001
            slope=(end+e[:,1]-e[:,0])/60.*1.e3
            for i in range(len(e)):
                pulses.append(dict(seed=s,dev_session=i,drift_ppm=ppm,offset_end_ms=end,
                    est_ppm=slope[i],error_ppm=slope[i]-ppm,only_start_residual_ms=end-e[i,0],
                    end_residual_ms=-e[i,1]))
    for k,rows in [('rank',data),('clock_profile',profiles),('pulses',pulses)]:write_rows(folder/(k+'.csv'),rows)
    put(folder/'summary.json',dict(rank_sessions=len(data),rank_with_pose=np.median([d['pose_free_rank'] for d in data]),
            fullrank_with_pose=sum(d['pose_free_rank']==30 for d in data),
            fixed_fullrank=sum(d['fixed_pose_rank']==10 for d in data),
            clock_sd_ms=np.median([d['clock_posterior_ms'] for d in data]),
            pulse_60s_ppm=distribution(np.abs([r['error_ppm'] for r in pulses if r['drift_ppm']==0]),'absolute')))
    log(run,'Development profiles and independent endpoint pulses complete')


if __name__=='__main__':profile(Path(sys.argv[1]))
