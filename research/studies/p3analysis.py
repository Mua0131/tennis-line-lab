"""Prespecified statistical readout, independent of generation and fitting."""
from pathlib import Path
import sys
import numpy as np
from src.statistics.paired import Clusters,distribution,rate,limits,NA
from src.statistics.score import pooled,calls,summary,failure_codes,BINS,buckets
from src.inference.coverage import table,refits,full_pipeline
from src.inference.conformal import (POSITION,DISTANCE,TARGETS,SCORES,POLICIES,policy,interval,calibrate)
from src.inference.risk import operating,matched,curve,common_aurc
from src.inference.propagate import SOURCES
from .p3run import load_score,DOMAINS,record_folder,read_np
from .ledger import (SEEDS,NBOOT,parse,put,log,digest,write_rows,check_idx,receipt,manifest,verify_receipt)


def slice_data(x,m):return {k:y[m] for k,y in x.items()}


def boot(x,code,B=NBOOT):return Clusters(x['root'],code,B)


def new_tables():
    return {k:[] for k in ['summary','per_seed','failures','decisions','coverage','coverage_by_seed','subgroups',
            'policy','policy_by_seed','policy_bins','matched','area','quantiles','sources','versus_id']}


def add_stats(tabs,x,meta,B,locks,curvedir,ref=None,rich=True,levels=TARGETS,by_seed=True):
    tabs['summary'].append(summary(x,meta,B=B))
    tabs['failures'].append(failure_codes(x,meta))
    tabs['decisions'].extend(calls(x,meta))
    if by_seed:
        for seed in SEEDS:
            sub=slice_data(x,x['root']==seed)
            fields=dict(**meta,seed=seed)
            tabs['per_seed'].append(summary(sub,fields))
            for t in levels:
                for method in (POSITION+DISTANCE if rich else ('MahalanobisCP','EdgeCP')):
                    tabs['coverage_by_seed'].extend(table(sub,locks,method,t,fields))
            for method in (POLICIES if rich else ('cp',)):
                tabs['policy_by_seed'].append(operating(sub,method,locks,fields))
    for t in levels:
        for name in (POSITION+DISTANCE if rich else ('MahalanobisCP','EdgeCP')):
            rows=table(x,locks,name,t,meta,B,subgroups=rich)
            if name in SCORES and ref is not None:
                rows[0].update(full_pipeline(x,ref,name,t,B))
            tabs['coverage'].append(rows[0])
            tabs['subgroups'].extend(rows[1:])
    curves={};reps={}
    for policy_name in (POLICIES if rich else ('binary','cp')):
        pt=operating(x,policy_name,locks,meta,B)
        tabs['policy'].append(pt)
        for label,mask in zip(BINS,buckets(x['truth'])):
            tabs['policy_bins'].append(operating(x,policy_name,locks,{**meta,'bin':label},mask=mask))
        curves[policy_name]=curve(x,policy_name,locks)
        if policy_name=='binary':
            tabs['matched'].append({**pt,'target':'only','reachable':bool(pt['auto'])})
            tabs['area'].append({**meta,'policy':policy_name,'maximum':pt['coverage'],'area':NA,'normalized':NA})
        else:
            sel,area,draws=matched(x,policy_name,locks,B,meta)
            tabs['matched'].extend(sel);tabs['area'].append(area)
            if policy_name=='cp':reps=draws
    end,values=common_aurc(curves)
    for row in tabs['area'][-len(curves):]:
        row['common_max']=end
        row['common_area']=values[row['policy']]
    if curvedir:
        tag='__'.join(str(meta[k]) for k in meta)
        path=curvedir/(tag+'.npz')
        if path.exists():raise FileExistsError(path)
        np.savez(path,**curves)
    return reps


def summarize(run,proxy=None,Bsize=NBOOT):
    home=proxy or run/'phase3'
    if proxy is None:
        check_idx(home/'numerical_code.json')
        assert parse(home/'numeric.json')['cal']==digest(home/'cal_lock.json')
    out=home/'tables'
    curves=out/'curves'
    curves.mkdir(parents=True,exist_ok=False)
    locks=parse(home/'cal_lock.json')['thresholds']
    calibration=load_score(home,'cal','ID')
    refs=refits(calibration,boot(calibration,330070,Bsize))
    tabs=new_tables()
    for seed in SEEDS:
        c=locks[str(seed)]
        sub=slice_data(calibration,calibration['root']==seed)
        assert calibrate(sub)==c['cal']
        for t in TARGETS:
            for name,q in c['cal'][str(t)].items():
                tabs['quantiles'].append(dict(seed=seed,nominal=t,method=name,**c['dev'],**{
                    'count':q['n'],'index':q['k'],'unbounded':q['unbounded'],'q':NA if q['unbounded'] else q['value']}))
    base_draws={}
    for j,domain in enumerate(DOMAINS):
        data=load_score(home,'sealed',domain)
        B=boot(data,330080+j,Bsize)
        add_stats(tabs,data,dict(domain=domain),B,locks,curves,ref=refs)
        # Conditional coverage and review deltas vs independent ID. Both retain the same calibrated cutoffs.
        for name in ('MahalanobisCP','EdgeCP'):
            for t in TARGETS:
                b,v,sz=interval(data,name,t,locks)
                rows=[('coverage',v,data['eligible']),('bounded',b,np.ones(len(b),bool)),('size',sz,b)]
                if t==95 and name=='EdgeCP':
                    a,_,_=policy(data,'cp',locks)
                    rows.extend([('review',a==0,np.ones(len(a),bool)),('risk',data['sign_error'],a!=0)])
                for k,y,mask in rows:
                    v,g=B.sample(y,mask,-1.)
                    basekey=name,t,k
                    if domain=='ID':
                        base_draws[basekey]=np.mean(y[mask]),v,g
                    else:
                        mean,z,zg=base_draws[basekey]
                        ok=g&zg
                        lo,hi=limits((v-z)[ok])
                        tabs['versus_id'].append(dict(domain=domain,method=name,nominal=t,metric=k,
                                      reference=mean,diff=np.mean(y[mask])-mean if mask.any() else NA,lo=lo,hi=hi,usable=int(ok.sum())))
        for source in SOURCES+('laplace',):
            se=[]
            for seed in SEEDS:
                a=record_folder(home,'sealed',domain,seed)
                se.append(read_np(a/'predictions/Ours.cov.npz')[source])
            mat=np.concatenate(se)[data['eligible']]
            row=dict(domain=domain,source=source,n=len(mat))
            if len(mat):
                total=np.mean(mat,axis=0)
                row.update(trace_xy=total[0,0]+total[1,1],cross_xy=total[0,1])
                for i,key in enumerate(['x','y','edge','time']):
                    row[key+'_var']=total[i,i];row[key+'_rms_sd']=np.sqrt(total[i,i])
            tabs['sources'].append(row)
        log(run,'P3 coverage + risk '+domain)
    for name,d in tabs.items():write_rows(out/(name+'.csv'),d)
    put(out/'scripts.json',dict(analysis=digest(Path(__file__)),bootstrap=Bsize,score_cutoff='post-prediction',
                               curves=['automatic_fraction','conditional_error','wrong','auto','threshold','cumulative_area']))
    receipt(out,'statistics.json',dict(B=Bsize,tables={k:len(v) for k,v in tabs.items()}))


if __name__=='__main__':
    if len(sys.argv)>2:summarize(Path(sys.argv[1]),Path(sys.argv[2]),64)
    else:summarize(Path(sys.argv[1]))
