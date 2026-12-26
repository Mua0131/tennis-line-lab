import numpy as np
from src.inference.conformal import policy,calibrate,ranking,interval
from src.inference.risk import count,operating,ranks,matched,_reach,curve,common_aurc
from src.inference.coverage import table,refits,full_pipeline,_pipeline
from src.statistics.paired import Clusters


def fixture(n=90):
    r=np.arange(n)%3
    a=np.arange(n)%7-3.
    x=dict(root=r,actual=a,eligible=(np.arange(n)%10!=6),sigma=np.ones(n),ok=(np.arange(n)%10!=6),
           id=np.arange(n),true_in=(a%2==0),sign_error=((a<=0)!=(a%2==0)),xy=np.abs(a)*1.1,
           edge=np.abs(a)*1.2,zd=np.abs(a)*1.2,md=np.abs(a)*.9,area_unit=np.ones(n)*5)
    lock={str(k):dict(dev=dict(fixed_band=1.),cal=calibrate({k1:q[r==k] for k1,q in x.items()})) for k in range(3)}
    return x,lock


def test_empty_denominator():
    x,c=fixture()
    x['eligible'][:]=False;x['ok'][:]=False
    a,_,_=policy(x,'cp',c)
    z=count(x,a)
    assert z['auto']==0 and z['risk']=='NA' and z['manual']==90
    y=table(x,c,'EdgeCP',95,{})[0]
    assert y['coverage']=='NA' and y['size_mean']=='NA' and y['all_hit_rate']==1 and y['fallback']==90
    points,risk,draws=matched(x,'cp',c,Clusters(x['root'],48,32),{})
    assert not any(z['reachable'] for z in points) and risk['area']=='NA'
    assert len(curve(x,'binary',c))==0


def test_monotone_ties_no_extrapolation():
    x,c=fixture()
    z=curve(x,'fixed',c)
    assert len(z)==4 and len(curve(x,'binary',c))==1
    assert np.all(np.diff(z[:,0])>0.) and np.all(np.diff(z[:,4])<0.)
    for a in z:
        take=(np.abs(x['actual'])>=a[4])&x['eligible']
        assert take.sum()==a[3] and x['sign_error'][take].sum()==a[2]
    p,t,b=matched(x,'fixed',c,Clusters(x['root'],28,12),{})
    assert not p[-1]['reachable'] and t['maximum']==.9
    z={k:curve(x,k,c) for k in ('binary','fixed','sigma','cp')}
    q,areas=common_aurc(z)
    assert q==.9 and areas['binary']=='NA'
    np.testing.assert_allclose([areas['fixed'],areas['cp']],areas['sigma'])


def test_reach_direct():
    x,c=fixture()
    B=Clusters(x['root'],84528,53)
    idx,end,cs=ranks(x,'fixed',c)
    targets=np.array([.1,.3,.4,.5,.75,.8,.85,.9,.95,1.0])
    out,area=_reach(B.W,idx,end,x['sign_error'],targets)
    for j,w in enumerate(B.W):
        indices=np.repeat(np.arange(len(w)),w)
        z=curve({k:v[indices] for k,v in x.items()},'fixed',c)
        np.testing.assert_allclose(area[j],z[-1,5])
        for l,t in enumerate(targets):
            a=z[z[:,0]<=t]
            target=a[-1,[3,2]] if len(a) and t<=z[-1,0] else [0.,0.]
            np.testing.assert_allclose(out[j,l],target)


def test_refit_direct():
    x,c=fixture(150)
    B=Clusters(x['root'],12,28)
    B2=Clusters(x['root'],13,28)
    refs=refits(x,B)
    R,q,b=refs['EdgeCP',95]
    actual=_pipeline(B2.W,x['root'],x['eligible'],x['zd'],x['sigma'],x['actual'],x['sign_error'],q,b,False)
    for j,w in enumerate(B.W):
        for k,root in enumerate(R):
            ids=np.repeat(np.arange(len(w)),w)
            ids=ids[x['root'][ids]==root]
            z=calibrate({k0:v[ids] for k0,v in x.items()})['95']['EdgeCP']
            assert z['unbounded']==(not b[j,k])
            if b[j,k]:assert z['value']==q[j,k]
            c[str(root)]['cal']['95']['EdgeCP']=z
        ids=np.repeat(np.arange(len(w)),B2.W[j])
        s={k:v[ids] for k,v in x.items()}
        y=table(s,c,'EdgeCP',95,{})[0]
        a=operating(s,'cp',c,{})
        np.testing.assert_allclose(actual[j],[y['eligible'],y['hit'],y['bounded'],y['size_mean']*y['bounded'],a['auto'],a['wrong']])
    z=full_pipeline(x,refs,'EdgeCP',95,B2)
    np.testing.assert_allclose(z['pipeline_coverage_lo'],np.quantile(actual[:,1]/actual[:,0],.025))
