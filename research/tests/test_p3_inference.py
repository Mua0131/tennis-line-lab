import numpy as np
import pytest
from dataclasses import replace
from src.acquisition.panel import SEEDS,panel,draws
from src.inference.propagate import predict_cov,perturb_material,local_map
from src.inference.conformal import (calibrate,decision,interval,order,rank,quad,IN,OUT,REVIEW,augmented_scores,
                                       ranking,policy,develop,gaussian)
from src.joint.engine import estimate,registry,curvature
from src.joint.reliability import Reliability
from src.statistics.score import calculate


@pytest.mark.parametrize('n,t,k',[(0,.95,1),(1,.90,2),(8,.9,9),(9,.9,9),(19,.95,19),(20,.95,20),
                                    (1999,.95,1900),(2000,.95,1901),(2000,.9,1801)])
def test_order_rank(n,t,k):
    out=order(np.arange(n,dtype=float)[::-1],t)
    assert out['k']==k and out['unbounded']==(k>n)
    assert out['value']==(None if k>n else k-1.)


def test_tie_bounds():
    assert order(np.ones(50),.9)['value']==1
    for v,t in [([np.inf],.5),([-1],.5),([1],0),([1],1)]:
        with pytest.raises(ValueError):order(v,t)
    a=np.array([-2.,-1.,0.,1.,2.,0.,-3.])
    h=np.array([1.,1.,1.,1.,1.,0.,.1])
    v=np.array([True]*6+[False])
    assert decision(a,h,v).tolist()==[IN,IN,REVIEW,REVIEW,OUT,IN,REVIEW]
    assert not decision(a,np.ones(len(a))*20.,v).any()


def test_spd():
    np.testing.assert_allclose(quad(np.array([[3.,8.]]),np.diag([1.,4.])[None]),5.)
    with pytest.raises(np.linalg.LinAlgError):quad(np.zeros((1,2)),np.diag([-1.,1.])[None])
    with pytest.raises(ValueError):quad(np.zeros((1,2)),np.array([[[1.,1.],[0.,1.]]]))
    assert gaussian(95,False)==pytest.approx(1.9599639845)
    assert gaussian(95,True)**2==pytest.approx(5.9914645471)


def gate_panel(views=2,n=24,**kw):
    seed=SEEDS[0]
    p,h=panel(draws(3,'gate',303,seed,n),views=views,**kw)
    o=registry('Ours')
    m=Reliability.constant()
    a=estimate(p,o,m)
    return p,h,o,m,a


@pytest.mark.parametrize('views',[2,3,4])
def test_local_law(views):
    p,h,o,m,a=gate_panel(views)
    x=predict_cov(p,o,m,a,chunk=5)
    assert x['usable'].all()
    assert x['schur_error'].max()<1.e-7
    for k in ['laplace','all']:
        assert np.all(np.linalg.eigvalsh(x[k][:,:2,:2])>0)
    np.testing.assert_allclose(x['all'],sum(x[k] for k in ['detector','calibration','clock','contact']))
    score=augmented_scores(calculate(p,h,a,SEEDS[0]),x)
    assert np.all(score['minor']<=score['major'])
    assert np.allclose(score['area_unit'],np.pi*score['minor']*score['major'])
    with pytest.raises(ValueError):predict_cov(p,o,m,a.subset(np.arange(23,-1,-1)))


def test_contact_central_steps():
    p,h,o,m,a=gate_panel(n=16)
    v=p.valid
    args=a.z,p.camera,a.state[:,10:].reshape(-1,2,10),p.time+a.dt[:,:,None],p.width,v
    u,e,g=perturb_material(*args,1.e-3)
    y,b,h1=perturb_material(*args,1.e-4)
    np.testing.assert_allclose(u,y,atol=2.e-6,rtol=1.e-5)
    np.testing.assert_allclose(e,b,atol=1.e-7,rtol=1.e-5)
    np.testing.assert_allclose(g,h1,atol=1.e-7,rtol=1.e-5)
    np.testing.assert_allclose(g[:,0],20.,atol=1.e-8)
    assert np.max(abs(u[...,3:]))==0.
    assert np.median(np.abs(e[:,3:]))>0.


def test_end_to_end_pixel_derivative():
    p,h,o,m,a=gate_panel(n=4,ideal=True,integrated=True)
    J=local_map(p,o,m,a)[3]
    # End-to-end: re-optimize both perturbations, compare to local influence.
    k=17
    for axis in (0,1):
        d=np.zeros_like(p.u); d[:,1,k,axis]=1.e-4
        plus=estimate(replace(p,u=p.u+d),o,m)
        minus=estimate(replace(p,u=p.u-d),o,m)
        def obj(v):return np.stack((v.z[:,0],v.z[:,1],v.d[:,0],v.z[:,2]),1)*1.e3
        fd=(obj(plus)-obj(minus))/2.e-4
        np.testing.assert_allclose(J[:,:,1,k,axis],fd,atol=3.e-4,rtol=5.e-4)


def test_all_rejected_and_bounded_cal_rules():
    seed=SEEDS[0]
    p,h,o,m,a=gate_panel(miss=1.)
    cov=predict_cov(p,o,m,a)
    x=augmented_scores(calculate(p,h,a,seed),cov)
    assert not x['eligible'].any()
    lock={str(seed):dict(dev=dict(fixed_band=.2),cal=calibrate(x))}
    b,c,s=interval(x,'EdgeCP',95,lock)
    assert not b.any() and c.all() and not s.any()
    assert not policy(x,'cp',lock)[0].any()
    with pytest.raises(ValueError):develop(x)
    p,h,o,m,a=gate_panel()
    y=augmented_scores(calculate(p,h,a,seed),predict_cov(p,o,m,a))
    b,c,s=interval(y,'EdgeCP',95,lock)
    assert not b.any() and c.all()
    lock[str(seed)]['cal']=calibrate(y)
    b,c,s=interval(y,'MahalanobisCP',95,lock)
    assert b.all() and c.sum()==24 and np.all(s>0)
    z={k:y[k] for k in ['eligible','root','actual','sigma']}
    for name in ['fixed','sigma','cp','binary']:
        decision0=policy(z,name,lock)[0]
        assert np.array_equal(decision0,policy(y,name,lock)[0])
        if name!='binary':ranking(z,name,lock)
