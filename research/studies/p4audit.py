"""Independent verification after all locked arms have scored. No solver adjustments."""
import sys
from pathlib import Path
import numpy as np
from src.acquisition.panel import session_ids
from .records import *
from .p4design import MINE,P,DOMAINS4,REF,BITS,EXTRA,usable
from .p3run import record_folder


def verify(run):
    home=run/'phase4';dest=home/'audit'
    check_idx(home/'numerical_code.json')
    results=parse(home/'numeric.json')
    for path,value in results['receipts'].items():assert digest(home/path)==value
    for path in ('direction/done.json','mining/complete.json','labelled/complete.json','models/done.json',
                 'tables/statistics.json'):verify_receipt(home/path)
    outdir=home/'models'
    cal=parse(home/'cal_lock.json');dev=parse(home/'dev_lock.json')
    method=parse(outdir/'arms.json')
    assert results['cal']==digest(home/'cal_lock.json') and results['dev']==digest(home/'dev_lock.json')
    assert results['models']==cal['weights']==dev['weights']==digest(outdir/'models.json')
    for lock in [dev,cal]:
        for src,v in lock['sources'].items():assert digest(home/src)==v
    targets=parse(home/'mining/probabilities.json')
    labels=set()
    fit_ids=set();test_ids=set();neg=0;pred=0;rows=0;dev_n=0;mine_n=0
    cases={};details=[];qmax=0.
    def handle(path):
        meta=parse(path/'input.json')
        expected=session_ids(4,meta['role'],meta['batch'],meta['seed'],0,meta['n'])
        p=Public.read(path/'public/obs.npz')
        assert digest(path/'private/ref.npz')==meta['ref']
        assert digest(path/'public/obs.npz')==meta['pub']
        assert np.array_equal(p.session,expected)
        assert not labels.intersection(expected) and len(np.unique(expected))==len(expected)
        labels.update(expected)
        if meta['role']=='fit':fit_ids.update(expected)
        if meta['role'] in ('test','shift','hard_test'):test_ids.update(expected)
        return p
    for s in SEEDS:
        dev_n+=len(handle(home/'direction'/str(s)).session)
        mi=home/'mining'/str(s)
        mine_n+=len(handle(mi).session)
        cells=read_np(mi/'private/strata.npz')['cells']
        sc=read_np(mi/'scores/Ours.npz')
        wrong=(~sc['ok'])|((sc['actual']<=1.e-9)!=sc['true_in'])
        h=[]
        for j in range(64):
            for keep in [6,5,4,3,2,1,0]:
                w=(BITS[cells,:keep]==BITS[j,:keep]).all(axis=1)
                if w.sum()>=P['sparse_min_n'] or not keep:break
            h.append((wrong[w].sum()+1.)/(w.sum()+2.))
        guess=.25*REF+.75*REF*np.array(h)/np.sum(REF*np.array(h))
        np.testing.assert_allclose(guess,targets[str(s)],rtol=0.,atol=1.e-14)
        A={}
        for arm in ['Base',*EXTRA]:
            folder=home/'labelled'/arm/str(s)
            p=handle(folder)
            a=read_np(folder/'private/index.npz')
            mask=usable(p)
            assert np.array_equal(a['accepted'],mask)
            A[arm]=(p.session,mask)
        seen=read_np(outdir/f'fit_ids_{s}.npz')
        plan=read_rows(outdir/'plan.csv')
        for r in plan:
            key=r['name'];method0=r['method'];n=int(r['base']);j=int(r['new'])
            uid=seen[key]
            assert set(uid)<=fit_ids and len(np.unique(uid))==len(uid)
            expected=A['Base'][0][:n][A['Base'][1][:n]]
            if method0 in EXTRA:
                plus=A[method0][0][:j][A[method0][1][:j]]
                if r['comparison']=='effective':plus=plus[:min(A[k][1][:j].sum() for k in EXTRA)]
                expected=np.concatenate((expected,plus))
            assert np.array_equal(expected,uid)
        for stage in ('dev','cal','sealed'):
            for domain in DOMAINS4 if stage=='sealed' else ['Reference']:
                folder=record_folder(home,stage,domain,s)
                p=handle(folder)
                done=verify_receipt(folder/'done.json')
                seal=parse(folder/'sealed.json')
                assert seal['files']==manifest(folder/'predictions') and seal['at']<=done['scored_at']
                if stage=='dev':assert done['scored_at']<=dev['at']
                if stage=='cal':assert dev['at']<seal['at']<=done['scored_at']<=cal['at']
                if stage=='sealed':
                    assert cal['at']<seal['at'] and parse(folder/'input.json')['cal']==results['cal']
                truth=read_np(folder/'private/ref.npz')['g']
                for item in method:
                    name=item['name']
                    path=folder/'predictions'/(name+'.npz')
                    x=read_np(folder/'scores'/(name+'.npz'))
                    a=reload_prediction(path)
                    c=read_np(path.with_suffix('.cov.npz'))
                    assert np.array_equal(a.session,p.session) and np.array_equal(a.ok,x['ok'])
                    assert np.array_equal(x['id'],a.session)
                    assert all(np.isfinite(t).all() for v in (x,a.arrays(),c) for t in v.values())
                    assert np.all(np.linalg.eigvalsh(c['all'][c['usable'],:2,:2])>0.)
                    if name.startswith('NoUpdate_'):
                        base='Base_'+name.split('_')[1]+'_0'
                        for ext in ['.npz','.cov.npz']+(['.sets.npz'] if stage=='sealed' else []):
                            assert digest(folder/'predictions'/(base+ext))==digest(folder/'predictions'/(name+ext))
                        assert digest(folder/'scores'/(base+'.npz'))==digest(folder/'scores'/(name+'.npz'))
                        neg+=len(x['id'])
                    assert np.array_equal(x['eligible'],c['usable']&a.ok)
                    v=x['eligible']
                    pred+=1
                    rows+=len(p.session)
                    if stage=='dev':continue
                    lock=cal['thresholds'][name][str(s)]['cal']
                    if stage=='cal':
                        for t in (90,95):
                            for methodname,k in [('MahalanobisCP','md'),('EdgeCP','zd'),('AbsoluteCP','edge'),('EuclideanCP','xy')]:
                                q=lock[str(t)][methodname]
                                j=((int(v.sum())+1)*t+99)//100
                                assert j==q['k'] and q['n']==v.sum()
                                qmax=max(qmax,abs(sorted(x[k][v])[j-1]-q['value']))
                        continue
                    areas=read_np(folder/'predictions'/(name+'.sets.npz'))
                    assert all(np.isfinite(t).all() for t in areas.values())
                    delta=1000.*(truth[:,15]-a.d[:,0])
                    np.testing.assert_allclose(x['edge'][v],np.abs(delta[v]),rtol=0.,atol=1.e-9)
                    L,U=areas['range_mm_95'].T
                    decision=np.where(v&(U<=1.e-9),1,np.where(v&(L>1.e-9),-1,0))
                    assert np.array_equal(decision,areas['call_cp'])
                    inside=v&(L<=1000.*truth[:,15])&(1000.*truth[:,15]<=U)
                    wrong=(decision!=0)&((decision==1)!=(truth[:,15]<=1.e-12))
                    assert not np.any(wrong&inside)
                    cases.setdefault((domain,name),[]).append(dict(e=np.abs(delta[a.ok]),auto=(decision!=0).sum(),w=wrong.sum(),hit=inside.sum()))
        log(run,f'P4 independent replay verified {s}, cumulative {rows} estimate rows')
    assert qmax<1.e-9 and not test_ids.intersection(fit_ids)
    assert all(int(x)//10**13==4 for x in labels)
    policies={(y['domain'],y['model']):y for y in read_rows(home/'tables/policy.csv') if y['policy']=='cp'}
    cov={(y['domain'],y['model']):y for y in read_rows(home/'tables/coverage.csv') if y['method']=='EdgeCP' and y['nominal']=='95'}
    for y in read_rows(home/'tables/summary.csv'):
        k=y['domain'],y['model']
        empirical=cases.pop(k)
        value=np.concatenate([v['e'] for v in empirical])
        assert len(value)==int(y['valid'])
        assert abs(np.quantile(value,.95)-float(y['edge_p95']))<1.e-9
        assert int(policies[k]['auto'])==sum(x['auto'] for x in empirical)
        assert int(policies[k]['wrong'])==sum(x['w'] for x in empirical)
        assert int(cov[k]['hit'])==sum(x['hit'] for x in empirical)
    assert not cases
    if results['network']:raise RuntimeError('Positive gate requires further controlled experiment')
    payload=dict(verified=True,session_ids=len(labels),mining=mine_n,directional=dev_n,fit=len(fit_ids),test=len(test_ids),
                 sealed_and_cal_dev_fits=pred,scored_rows=rows,no_update_rows=neg,order_error=qmax,
                 numerical_code=digest(home/'numerical_code.json'),analysis=digest(home/'tables/statistics.json'),script=digest(Path(__file__)))
    put(dest/'verification.json',payload)
    log(run,'P4 audit '+str(payload))


if __name__=='__main__':verify(Path(sys.argv[1]))
