import numpy as np
import pytest
from experiments.design import cells,public_readout,camera_pair,clean_pixels,noisy_pixels
from src.adapters.readout import predict
from src.adapters.l0_frozen import fit_contacts
from src.physics.flight import Incoming
from src.simulation.sample import matched
from src.config import suite
from src.eval.metrics import bucket,counts,stats


def test_timing_contrasts(cfg):
    group = list(cells(cfg))
    assert len(group)==len({x.cell_id for x in group})==120
    for x in group:
        t = x.times('physical')
        assert x.nframes==(8 if x.panel=='eight' else {60:7,120:13,240:25}[x.fps])
        assert np.allclose(t[1]-t[0], x.delay_s)
        assert np.array_equal(t,x.times('known'))
        assert np.array_equal(x.times('index'),x.times('sync'))
        assert np.allclose(x.times('sync')[1]-x.times('tag')[1],x.delay_s)
        if x.panel=='main':
            assert x.delay_s==[0.,.25,.5,1.][x.slot]/x.fps
        assert np.allclose(np.diff(t,axis=1),1/x.fps)


def inputs(cfg):
    p = matched(suite(cfg,'gate')[:12],cfg)
    spec = public_readout(cfg)
    c = camera_pair(cfg)
    branch = Incoming(p.q,p.v,p.tb,spec.ball)
    x = next(y for y in cells(cfg) if (y.fps,y.slot,y.sigma_px)==(120,3,1))
    uv,valid = clean_pixels(c,branch,x)
    noisy = noisy_pixels(c,uv,valid,x,p.noise,240)
    return p,spec,np.stack([a.P for a in c]),x.times('known'),noisy


def test_readout_equivalent_and_invariant(cfg):
    p,spec,P,t,uv = inputs(cfg)
    q,tb,ok = fit_contacts(P,t,uv)
    y = predict(P,t,uv,spec)
    assert np.array_equal(ok,y.valid) and ok.all()
    assert np.max(abs(y.q-q))<1e-11 and np.max(abs(y.tb-tb))<1e-11
    alt = predict(P[::-1]*np.array([-2.,.3])[:,None,None],t[::-1],uv[:,::-1],spec)
    assert np.max(abs(alt.q-q))<1e-11 and np.max(abs(alt.tb-tb))<1e-11
    zero = predict(P,t+.011,uv,spec)
    assert np.max(abs(zero.q-q))<1.e-10
    assert np.max(abs(zero.tb-tb-.011))<1e-11
    # Changing held-out truths cannot alter the predictor.
    p.q[:] = np.nan
    p.tb[:] = np.nan
    assert np.array_equal(predict(P,t,uv,spec).q,y.q)


def test_missing_and_failure_preservation(cfg):
    p,spec,P,t,uv = inputs(cfg)
    uv[0,0,0] = np.nan
    pred = predict(P,t,uv,spec)
    assert len(pred.valid)==len(p.q) and not pred.valid[0] and pred.valid[1:].all()
    assert np.isnan(pred.q[0]).all() and pred.status[0]=='missing'
    degenerate = predict(P,t*0,uv,spec)
    assert not degenerate.valid.any()
    assert (degenerate.status[1:]=='rank').all()


def test_shared_trigger_noise(cfg):
    p = matched(suite(cfg,'gate')[:3],cfg)
    cams = camera_pair(cfg)
    arrays = []
    for x in cells(cfg):
        if x.panel!='main' or x.sigma_px!=1:
            continue
        clean = np.full((3,2,x.nframes,2),500.)
        value = noisy_pixels(cams,clean,np.ones(clean.shape[:-1],bool),x,p.noise,240)
        arrays.append(value[:,:,::x.fps//60,:])
    assert all(np.array_equal(y,arrays[0]) for y in arrays)


def test_right_boundaries_and_zero():
    assert np.array_equal(bucket([-5,0,4.999,5,19.999,20,50,50.01,100,101]),[1,0,0,1,1,2,2,3,3,4])
    c = counts([-2,0,1,2],[3,0,-1,np.nan])
    assert (c['in_to_out'],c['out_to_in'],c['valid'],c['failed'],c['exact_line'])==(1,1,3,1,1)
    assert np.isnan(counts([0],[np.nan])['accuracy_pct'])
    assert stats([3.,4.])['rmse']==pytest.approx(np.sqrt(12.5))
