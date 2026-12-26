"""Independent direct re-count using sealed ellipses, intervals and ordered ranks."""
from pathlib import Path
import sys, numpy as np
from scipy.stats import betabinom
from src.acquisition.panel import SEEDS,ROLES,session_ids
from src.inference.propagate import SOURCES
from .p3run import DOMAINS,record_folder
from .records import *


def reference_rank(m,n,t,count):
    # Continuous exchangeable scores; calibration CDF at rank k has a beta law.
    # Three independent seeds with the same m and n. No resampling of the held-out outcomes.
    k=((m+1)*t+99)//100
    pmf=betabinom.pmf(np.arange(n+1),n,k,m+1-k)
    pmf/=pmf.sum()
    y=np.convolve(np.convolve(pmf,pmf),pmf)
    z=np.cumsum(y)
    return dict(cal=m,test=n,k=k,theory=k/(m+1),lower=float(np.searchsorted(z,.025)/(3*n)),
                upper=float(np.searchsorted(z,.975)/(3*n)),observed=count/(3*n))


def verify(run):
    home=run/'phase3';out=home/'audit'
    out.mkdir(parents=True,exist_ok=False)
    check_idx(home/'numerical_code.json')
    prior=parse(home/'numeric.json')
    dev=parse(home/'dev_lock.json');cal=parse(home/'cal_lock.json')
    assert dev['at']<cal['at']<prior['completed']
    for file,hh in prior['files'].items():assert digest(home/file)==hh
    for lock in [dev,cal]:
        for f,s in lock['sources'].items():assert s==digest(home/f)
        assert lock['model']==digest(run/'development/frozen_thresholds.yaml')
    assert prior['dev']==digest(home/'dev_lock.json') and prior['cal']==digest(home/'cal_lock.json')
    keys=set();counts={};dep={};areas={};audit=[]
    maxerr=0.;maxq=0.
    all_headers=0;sets=0;sessions=0;files=0;solves=0
    for stage in ['dev','cal','sealed']:
        for domain in DOMAINS if stage!='cal' else ['ID']:
            for seed in SEEDS:
                root=record_folder(home,stage,domain,seed)
                r=verify_receipt(root/'done.json')
                files+=len(r['files'])
                f=parse(root/'input.json')
                seal=parse(root/'sealed.json')
                assert seal['at']<=r['scored_at'] and seal['files']==manifest(root/'predictions')
                if stage=='dev':assert r['scored_at']<=dev['at']
                if stage=='cal':assert dev['at']<seal['at']<=r['scored_at']<=cal['at']
                if stage=='sealed':assert cal['at']<seal['at']
                uid=session_ids(3,f['role'],f['batch'],seed,0,f['n'])
                assert f['role']==(stage if stage!='sealed' else 'test' if domain=='ID' else 'shift')
                assert not keys.intersection(uid)
                keys.update(uid);all_headers+=1;sessions+=len(uid)
                x=read_np(root/'scores/Ours.npz')
                assert np.array_equal(uid,x['id'])
                a=reload_prediction(root/'predictions/Ours.npz')
                g=read_np(root/'private/ref.npz')['g']
                C=read_np(root/'predictions/Ours.cov.npz')
                for q in [x,a.arrays(),C]:
                    assert all(np.isfinite(w).all() for w in q.values())
                maxerr=max(maxerr,C['schur_error'].max())
                np.testing.assert_allclose(C['all'],sum(C[k] for k in SOURCES[:-1]),rtol=0,atol=1.e-10)
                v=x['eligible']
                assert np.array_equal(v,a.ok&C['usable'])
                delta=(a.z[:,:2]-g[:,:2])*1000.
                qxy=C['all'][v,:2,:2]
                md=np.sqrt(np.einsum('ni,nij,nj->n',delta[v],np.linalg.inv(qxy),delta[v]))
                err=1000.*np.abs(a.d[:,0]-g[:,15])
                ze=err[v]/np.sqrt(C['all'][v,2,2])
                np.testing.assert_allclose(md,x['md'][v],atol=1.e-8,rtol=1.e-8)
                np.testing.assert_allclose(ze,x['zd'][v],atol=1.e-8,rtol=1.e-8)
                if stage=='cal':
                    for t in (90,95):
                        for name,y in [('MahalanobisCP',md),('EdgeCP',ze),('AbsoluteCP',err[v]),('EuclideanCP',np.linalg.norm(delta[v],axis=1))]:
                            q=cal['thresholds'][str(seed)]['cal'][str(t)][name]
                            k=((len(y)+1)*t+99)//100
                            assert k==q['k'] and q['n']==len(y) and not q['unbounded']
                            maxq=max(maxq,abs(float(sorted(y)[k-1])-q['value']))
                if stage!='sealed':continue
                released=read_np(root/'predictions/Ours.sets.npz')
                assert np.array_equal(released['eligible'],v)
                sets+=len(v)
                for t in (90,95):
                    s=str(t)
                    assert np.array_equal(released['finite_xy_'+s],v) and np.array_equal(released['finite_d_'+s],v)
                    theta=np.deg2rad(released['angle_deg'][v]);c=np.cos(theta);q=np.sin(theta)
                    d1,d2=delta[v].T
                    aa,bb=released['axes_mm_'+s][v].T
                    xy=((d1*c+d2*q)/aa)**2+((d2*c-d1*q)/bb)**2<=1.
                    edge=g[:,15]*1000.
                    L,U=released['range_mm_'+s].T
                    hit=(edge[v]>=L[v])&(edge[v]<=U[v])
                    for k,y,sz in [('EdgeCP',hit,(U-L)[v]),('MahalanobisCP',xy,np.pi*aa*bb)]:
                        key=(domain,k,t)
                        z=counts.setdefault(key,np.zeros(3))
                        z+=np.array([len(y),y.sum(),sz.sum()])
                call=np.where(v&(U<=1.e-9),1,np.where(v&(L>1.e-9),-1,0))
                assert np.array_equal(call,released['call_cp'])
                wrong=(call!=0)&((edge<=1.e-9)!=(call==1))
                assert not np.any(wrong[v]&hit)
                dep.setdefault(domain,np.zeros(2))[:]+=np.array([np.sum(call!=0),wrong.sum()])
    assert maxq<1.e-7
    # Phase keys are exclusive across phases and MC subtrials. No trajectory crosses a split.
    assert all(int(k)//10**13==3 for k in keys)
    for seed in SEEDS:
        base=home/'mc'/str(seed)
        cc=verify_receipt(base/'done.json')
        files+=len(cc['files'])
        par=read_np(base/'parent.npz')['session']
        assert not keys.intersection(par)
        keys.update(par)
        for fp in sorted(base.glob('*.scores.npz')):
            v=read_np(fp)
            assert not keys.intersection(v['id']) and set(v['parents'])<=set(par)
            keys.update(v['id'])
            solves+=len(v['id'])
        assert cc['solves']==len(par)*len(SOURCES)*cc['draws_per_source']
    assert solves==len(SEEDS)*frozen(run)['budget']['mc_cases']*frozen(run)['budget']['mc_resamples']*len(SOURCES)
    for stage in ['dev','sealed']:
        box=home/'cases'/stage
        r=verify_receipt(box/'complete.json')
        top=read_rows(box/'top15.csv')
        assert set(int(y['id']) for y in top)<=keys
        assert all(y['replayed']=='True' and y['source'].startswith('records/'+stage+'/') for y in top)
    verify_receipt(home/'tables/statistics.json')
    for y in read_rows(home/'tables/coverage.csv'):
        name=y['method'];t=int(y['nominal']);dom=y['domain']
        if name not in ('MahalanobisCP','EdgeCP'):continue
        k=(dom,name,t)
        m,a,size=counts.pop(k)
        assert (m,a)==(int(y['eligible']),int(y['hit']))
        np.testing.assert_allclose(float(y['size_mean']),size/m,rtol=1.e-10)
        if dom=='ID':
            q=frozen(run)['budget']
            audit.append(dict(method=name,t=t,**reference_rank(q['cal'],q['core'],t,int(a))))
    for y in read_rows(home/'tables/policy.csv'):
        if y['policy']=='cp':assert tuple(dep.pop(y['domain']))==(int(y['auto']),int(y['wrong']))
    assert not counts and not dep
    write_rows(out/'rank_reference.csv',audit)
    result=dict(verified=True,stage_headers=all_headers,records=sessions,sets=sets,solves=solves,
                disjoint_identifiers=len(keys),files_checked=files,schur_error_mm2=maxerr,max_order_error=maxq,
                test_after_cal=True,verification_source=digest(Path(__file__)))
    put(out/'verification.json',result)
    log(run,'P3 audit '+str(result))


if __name__=='__main__':verify(Path(sys.argv[1]))
