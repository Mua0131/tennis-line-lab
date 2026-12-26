import numpy as np
import pytest
from src.statistics.paired import Clusters,limits,wilson
from src.statistics.score import buckets,compare,summary,calls,pooled,calculate
from src.joint.engine import registry,estimate
from src.acquisition.panel import panel,draws,SEEDS


@pytest.mark.parametrize('q',[-1.,0.,.5,.95,1.])
def test_weighted_cluster_bootstrap(q):
    g=np.random.default_rng(345)
    groups=np.repeat([1,2,3],[33,32,36])
    a=g.normal(size=101)
    a[::7]=1.
    m=g.random(101)<.9
    b=Clusters(groups,B=213)
    p,ok=b.sample(a,m,q)
    assert ok.all()
    for i,w in enumerate(b.W):
        vals=np.repeat(a[m],w[m].astype(int))
        assert abs(p[i]-(np.mean(vals) if q<0 else np.quantile(vals,q)))<1.e-11
    assert b.ci(a,np.zeros(101,bool))==('NA','NA')


def test_zero_errors():
    assert wilson(0,1)[0]==0
    assert wilson(1,1)[1]==1
    assert wilson(0,0)==('NA','NA')


def test_boundaries_mm():
    b=buckets(np.array([0,4.9,5.,5.1,20.,50.,50.1,100.,100.1]))
    assert [int(k.sum()) for k in b]==[9,2,2,2,2,1,1]


def test_aggregate_failure():
    p,h=panel(draws(2,'gate',331,SEEDS[2],31),miss=1.)
    a=calculate(p,h,estimate(p,registry('Ours')),SEEDS[2])
    row=summary(a,{})
    assert row['invalid']==31 and row['edge_p95']=='NA'
    assert calls(a,{})[0]['accuracy']=='NA'
    assert compare(a,a,Clusters(a['root'],B=20),{})['edge_p95_diff']=='NA'


def test_paired_agreement():
    p,h=panel(draws(2,'gate',332,SEEDS[0],19))
    a=calculate(p,h,estimate(p,registry('Ours')),SEEDS[0])
    assert compare(a,a,Clusters(a['root'],B=50),{})['edge_p95_diff_hi']==0.
    w=dict(a,id=a['id'][::-1])
    with pytest.raises(ValueError):compare(a,w,Clusters(a['root'],B=50),{})
