"""Post-processing quality checks for P2 with an independent scoring path."""
import csv,sys,itertools
import numpy as np
from .ledger import (Path,check_idx,parse,read_rows,write_rows,log,digest,manifest,receipt,
                     verify_receipt,SEEDS,PLAN,put,now)
from .p2matrix import design
from .records import frozen,block,scorepath,read_np,fitted,method2,Public,Hidden,prepare_pair
from src.acquisition.panel import draws
from src.joint.engine import estimate,Result
from src.physics.impact import Impact,Ball
from src.physics.footprint import swept_distance
from src.statistics.paired import limits
from src.statistics.score import pooled


def panels_disjoint(run):
    specs=read_rows(run/'development/roles.csv')
    intervals=[(int(a['first']),int(a['last']),a['role']) for a in specs]
    p2=read_rows(run/'phase2/sessions.csv')
    intervals+=list({(int(a['start']),int(a['end']),'p2-test') for a in p2})
    intervals.sort()
    for a,b in zip(intervals,intervals[1:]):assert a[1]<b[0]
    return intervals


def verify(run):
    r=run/'phase2'
    folder=r/'audit'
    folder.mkdir(exist_ok=False)
    rec=parse(r/'numeric.json')
    assert parse(r/'start.json')['started_at']>parse(run/'development/dev_complete.json')['verified_at']
    dev=run/'development'
    assert digest(dev/'frozen_thresholds.yaml')==parse(r/'start.json')['threshold_hash']
    assert parse(run/'admission/proof.json')['verified_at']<parse(dev/'dev_complete.json')['verified_at']
    check_idx(r/'numerical_code.json')
    verify_receipt(r/'tables/statistics.json')
    cells=design(frozen(run)['budget'])
    ready=read_rows(r/'sessions.csv')
    by_key={(a['condition'],int(a['seed'])):a for a in ready}
    items=read_rows(r/'tables/summary.csv')
    lookup={(k['condition'],k['method']):k for k in items}
    assert len(lookup)==len(items)
    intervals=panels_disjoint(run)
    write_rows(folder/'distinct_panels.csv',[dict(start=x[0],end=x[1],role=x[2]) for x in intervals])
    seen=set()
    worst=0.;rows=samples=checks=files=0
    fallback=0
    for i,c in enumerate(cells):
        bag={k:[] for k in c.methods}
        for seed in SEEDS:
            loc=block(run,c,seed)
            assert digest(loc/'done.json')==by_key[c.key,seed]['sha']
            d=verify_receipt(loc/'done.json')
            files+=len(d['files'])
            input0=parse(loc/'input.json')
            assert d['scored_utc']>=parse(loc/'sealed.json')['time']
            P=Public.read(loc/'public/observations.npz')
            h=Hidden(**read_np(loc/'private/labels.npz'))
            assert len(P.session)==c.n
            assert digest(loc/'public/observations.npz')==input0['public']
            assert digest(loc/'private/labels.npz')==input0['private']
            for k in c.methods:
                path=loc/'predictions'/(k+'.npz')
                stamp=parse(path.with_suffix('.sealed.json'))
                assert stamp['created_utc']<=parse(loc/'sealed.json')['time']
                assert stamp['sha'][path.name]==d['files']['predictions/'+path.name]
                z=Result.read(path)
                assert all(np.isfinite(q).all() for q in z.arrays().values())
                x=read_np(scorepath(run,c,seed,k))
                assert np.array_equal(P.session,x['id']) and np.array_equal(P.session,z.session)
                assert np.array_equal(z.code==0,x['ok'])
                rows+=len(P.session)
                checks+=1
                assert np.array_equal(z.d[:,0]<=1.e-12,x['actual']<=1.e-9)
                assert np.array_equal(x['sign_error'],(z.d[:,0]<=1.e-12)!=(h.g[:,15]<=1.e-12))
                delta=h.g[:,:2]-z.z[:,:2]
                np.testing.assert_allclose(x['xy'],1.e3*np.hypot(delta[:,0],delta[:,1]),atol=2.e-11)
                np.testing.assert_allclose(x['edge'],1.e3*np.abs(h.g[:,15]-z.d[:,0]),atol=2.e-11)
                np.testing.assert_allclose(x['time'],1.e3*np.abs(h.g[:,2]-z.z[:,2]),atol=2.e-11)
                if c.task=='past':assert not np.any((z.diagnostics[...,6]>0)&(P.time>-.030))
                if c.group=='C' and c.task=='window' and c.level=='warm':
                    idx=np.flatnonzero(z.ok)[:24]
                    if len(idx):
                        event=Impact(z.z[idx,:2],z.z[idx,3:6],Ball())
                        d0=swept_distance(event)[0]-P.line[idx]
                        worst=max(worst,float(np.max(abs(d0-z.d[idx,0]))*1000))
                        samples+=len(idx)
                bag[k].append(x)
        if c.group!='X':
            for k in c.methods:
                ref=lookup[c.key,k]
                a=pooled(bag[k])
                v=a['ok']
                assert v.sum()==int(ref['valid']) and len(v)==int(ref['n'])
                if v.any():
                    for key in ('xy','normal','edge','time','vin','clock'):
                        t=a[key][v]
                        actual=[sum(t)/len(t),np.median(t),np.linalg.norm(t)/np.sqrt(len(t)),np.quantile(t,.95),max(t)]
                        table=[float(ref[key+'_'+x]) for x in ['mean','median','rmse','p95','max']]
                        np.testing.assert_allclose(actual,table,rtol=1.e-11,atol=1.e-10)
                else:fallback+=1
        if i%45==0:log(run,f'P2 independent audit: {i+1}/{len(cells)}')
    assert rows==rec['scores'] and worst<1.e-4
    # Independent direct resampling, matching the per-root PCG64 stream without histogram compression.
    c=cells[0]
    def read(k):return pooled([read_np(scorepath(run,c,s,k)) for s in SEEDS])
    a,b=read('Ours'),read('B3matched')
    valid=a['ok']&b['ok']
    indices=np.empty((PLAN['bootstrap'],len(valid)),np.int32)
    gen=np.random.default_rng(530000+c.batch)
    for i,s in enumerate(SEEDS):
        ids=np.flatnonzero(a['root']==s)
        for j in range(0,len(indices),100):
            indices[j:j+100,i*c.n:(i+1)*c.n]=ids[gen.integers(len(ids),size=(min(len(indices)-j,100),len(ids)))]
    deltas=[]
    for idx in indices:
        idx=idx[valid[idx]]
        deltas.append(np.quantile(a['edge'][idx],.95)-np.quantile(b['edge'][idx],.95))
    ci=limits(deltas)
    main=next(row for row in read_rows(r/'tables/paired.csv') if row['condition']==c.key and row['reference']=='B3matched' and row['treatment']=='Ours')
    np.testing.assert_allclose(ci,[float(main['edge_p95_diff_lo']),float(main['edge_p95_diff_hi'])],rtol=0,atol=1.e-10)
    result=dict(checked_predictions=checks,checked_rows=rows,files=files,primary_direct_interval=ci,contacts=samples,
                max_contact_difference_mm=worst,independent_panels=len(intervals),empty_cells=fallback,ok=True)
    put(folder/'verification.json',result)
    log(run,'P2 numerical audit passed '+str(result))
    return result


if __name__=='__main__':verify(Path(sys.argv[1]))
