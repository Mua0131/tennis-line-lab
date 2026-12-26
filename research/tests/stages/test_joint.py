from dataclasses import replace
import numpy as np
import pytest
from src.acquisition.panel import panel,draws,SEEDS,Public,replace_time
from src.joint.engine import estimate,registry,prepare
from src.joint.reliability import Reliability,weights
from src.joint.dynamics import common,impulse
from studies.gates import reference_controls,blind_check,transformations,linear_fixture,separated
from studies.derivatives import differential,check_schur


@pytest.fixture(scope='module')
def d():
    return draws(2,'gate',15,SEEDS[1],20)


@pytest.mark.parametrize('m',[2,3,4])
@pytest.mark.parametrize('mode',['B1','B2','B2clock','B3fixed','B3matched','Ours'])
def test_common_noiseless(m,mode,d):
    p,h=panel(d,m,ideal=True)
    a=estimate(p,replace(registry(mode),exact=True))
    assert a.ok.all()
    assert (np.linalg.norm(a.z[:,:2]-h.g[:,:2],axis=1)*1000<.1).all()
    assert np.max(abs(a.z[:,2]-h.g[:,2]))<1.e-6
    assert np.max(abs(a.d[:,0]-h.g[:,15]))<1.e-4


@pytest.mark.parametrize('m',[2,3,4])
def test_classic_and_corrected(m,d):
    p,h=linear_fixture(d,m)
    a=estimate(p,registry('B1raw'))
    assert a.ok.all() and abs(a.z[:,:2]-h.g[:,:2]).max()<1.e-8
    q,h=panel(d,m,ideal=True)
    raw=estimate(q,registry('B1raw'))
    assert abs(raw.z[:,:2]-h.g[:,:2]).max()>1.e-4


def test_branch_exposure_accuracy(d):
    p,h=panel(d,3,ideal=True,integrated=True,exp=2.)
    a=estimate(p,registry('Ours'))
    assert a.ok.all()
    assert np.max(abs(a.z[:,:2]-h.g[:,:2]))<1.e-4


def test_local_schur_matches_dense():
    assert len(check_schur())==36


def test_fd_regression():
    assert all(r['stable_pair'] for r in differential())


def test_high_order_dynamics_vs_reference():
    assert len(reference_controls(6))==6


def test_pose_origin_and_units():assert transformations()['clock_origin_mm']<.001


def test_no_private_features(tmp_path):
    assert blind_check(tmp_path)['rejected_keys']==10


def test_roles():assert separated(10)==720


def test_clock_convention_and_determinism(d):
    p,h=panel(d)
    q,b=panel(d,residual=1.)
    assert np.array_equal(p.u,q.u)
    assert np.array_equal(h.t,b.t)
    delta=b.t-q.time-q.warm.mean(-1)[:,:,None]
    assert np.max(abs(delta[:,1].mean(-1)-1/120))<.00006
    p2,h2=panel(d,4)
    for k,v in p.arrays().items():
        if v.ndim>1:np.testing.assert_allclose(v,p2.arrays()[k][:,:2],rtol=0,atol=1.e-12)
    with pytest.raises(TypeError):estimate(h,registry('Ours'))


def test_trace_preserved_and_bias_separate(d):
    p,h=panel(d,3)
    model=Reliability.fit([(p,h)],.0005)
    a,A=weights(p,model,True,True,True)
    b,B=weights(p,model,False,True,True)
    c,C=weights(p,model,True,False,True)
    def trace(L):
        q=L[p.valid]
        return (q[:,0]**2+2*q[:,1]**2+q[:,2]**2)/(q[:,0]*q[:,2]-q[:,1]**2)**2
    np.testing.assert_allclose(trace(A),trace(B),rtol=1.e-11)
    assert np.array_equal(a,b) and np.array_equal(A,C)
    assert np.array_equal(c,p.u)


@pytest.mark.parametrize('name',['B1','B2','B3matched','Ours'])
def test_causal_input(d,name):
    p,h=panel(d)
    y=p.u.copy()
    y[p.valid&(p.time>-.03)]+=17.
    method=replace(registry(name),past=True)
    r1=estimate(p,method)
    r2=estimate(replace(p,u=y),method)
    np.testing.assert_array_equal(r1.z,r2.z)
    assert np.max(r1.stats[:,3])==0 or not np.all(r1.ok)


@pytest.mark.parametrize('name',['B1raw','B1','B2','B3matched','Ours'])
def test_all_missing(d,name):
    p,h=panel(d,miss=1.)
    ans=estimate(p,registry(name))
    assert not ans.ok.any() and np.isfinite(ans.z).all()
