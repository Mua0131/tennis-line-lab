from dataclasses import replace
import numpy as np
import pytest
from src.physics.court import Court
from src.physics.impact import Ball,Impact,bounce,compression_max
from src.physics.flight import Trajectory, acceleration
from src.physics.footprint import swept_distance, call, court_margin


def test_court_outside_edges():
    c = Court()
    g = c.geometry()
    assert np.allclose(c.bounds(), [[-23.77,-4.115],[0.,4.115]])
    assert np.allclose(c.bounds(True), [[-23.77,-5.485],[0.,5.485]])
    assert c.contains([0.,4.115])
    assert not c.contains([1e-6,0.])
    assert c.contains([-1.,5.],True) and not c.contains([-1.,5.])
    assert g['paint_m']['near_baseline'][2]==0
    assert g['paint_m']['far_baseline'][0]==-23.77
    assert g['paint_m']['near_service'][2]-g['net']['x_m']==pytest.approx(6.4)
    assert g['net']['x_m']-g['paint_m']['far_service'][0]==pytest.approx(6.4)
    assert len(g['paint_m'])==11
    assert g['net']['center_height_m']==.914
    with pytest.raises(ValueError):
        Court(baseline_width_m=.101)


def test_launch_gravity_roots():
    b = Ball(cd=0.)
    p,v = np.array([-4.,.3,1.56]),np.array([14.,.5,-3.])
    tr = Trajectory.from_launch(p,v,np.zeros(3),b,.7,1.3)
    dt = (v[2]+np.sqrt(v[2]**2+2*b.g*(p[2]-b.radius)))/b.g
    assert abs(tr.tb-.7-dt)<2e-13
    assert np.linalg.norm(tr.event.q-p[:2]-v[:2]*dt)<1e-11
    with pytest.raises(ValueError):
        Trajectory.from_launch(p,v,np.zeros(3),b,.7,.71)


def test_analytic_vertical_drag():
    b = Ball()
    # Positive down, speed below the terminal speed.
    k = b.rho * np.pi*b.radius**2*b.cd/(2*b.mass)
    a = np.sqrt(b.g/k)
    t0 = np.arctanh(6./a)
    t = -.11
    tr = Trajectory(0.,Impact([0.,0.],[0.,0.,-6.],b))
    z = b.radius - (np.log(np.cosh(t0+t*np.sqrt(k*b.g)))-np.log(np.cosh(t0)))/k
    assert abs(tr.state(t)[0][2]-z) < 1.e-10


def test_spin_direction_and_dissipation():
    b = Ball(cl=.23)
    v = np.array([20.,0.,0.])
    a = acceleration(v, [0.,0.,150.], b)
    assert a[1]>0 and a[0]<0
    assert np.allclose(acceleration(v,v,b),acceleration(v,v,replace(b,cl=0)))
    assert np.allclose(acceleration(b.wind,[0.,40.,0.],b),[0.,0.,-b.g])


@pytest.mark.parametrize('mu',[0.,.05,.35,1.2])
def test_impulse_constraints(mu):
    b = Ball(friction=mu)
    rng = np.random.default_rng(194)
    v = rng.uniform([-.5,-3.,-14.],[34.,3.,-.4],size=(128,3))
    w = rng.normal(0,130,size=v.shape)
    vo,wo,J = bounce(v,w,b)
    assert np.allclose(vo[:,2],-b.restitution*v[:,2])
    assert np.allclose(b.mass*(vo-v),J)
    assert np.max(np.linalg.norm(J[:,:2],axis=1)-mu*J[:,2])<1e-13
    def kinetic(v,w):
        return .5*(b.mass*(v*v).sum(axis=1)+b.inertia*(w*w).sum(axis=1))
    assert np.all(kinetic(vo,wo)<=kinetic(v,w)+1e-12)
    vflat = [5.,0.,-4.]
    _,_,j = bounce(vflat,[0.,5./b.radius,0.],b)
    assert np.linalg.norm(j[:2])<1e-15


def test_continuity_and_derivative(flight):
    t0,t1 = flight.tb,flight.te
    for time in (t0,t1):
        p,v,w = flight.state(time)
        assert abs(p[2]-flight.event.ball.radius)<1e-14
        for direction in (-1.,1.):
            q,vv,ww = flight.state(time+direction*1e-9)
            assert np.max(abs(q-p))<4e-8 and np.max(abs(vv-v))<1e-5
    t = np.linspace(t0+1e-6,t1-1e-6,100)
    d = (flight.state(t+1e-8)[0]-flight.state(t-1e-8)[0])/2e-8
    assert np.max(abs(d-flight.state(t)[1]))<1.e-7
    c = flight.event
    s = np.linspace(0.,1.,50001)
    assert abs(c.compression(s).max()-compression_max(c.v[2],c.vo[2],c.ball.duration))<1.e-10
    with pytest.raises(ValueError):
        flight.state(flight.stop+.1)


def test_swept_ellipse_and_endpoints():
    b = Ball(ellipse=(1.15,.81),shift=.001)
    e = Impact([.031,.45],[19.,1.,-8.],b,[1.,150.,-202.])
    t = np.linspace(0.,1.,257)
    centers,L = e.ellipse_at(t)
    assert np.array_equal(centers[0],e.q) and not np.any(L[[0,-1]])
    for normal in [[1.,0.],[0.,1.],[-.6,.8]]:
        dist,s = swept_distance(e,normal,.03)
        c,m = e.ellipse_at(s)
        n = np.asarray(normal)
        d = m.T@n
        pt = c-m@(d/np.linalg.norm(d))
        assert abs(pt@n-.03-dist)<1e-12
        assert dist<=e.q@n-.03+1e-14
        assert dist+1e-10>=swept_distance(e,normal,.03,1024)[0]
        assert abs(dist-swept_distance(e,normal,.03,1024)[0])<1.e-11
    with pytest.raises(ValueError):
        swept_distance(e,[.5,0.])


def test_exact_tangent_and_sign():
    b = Ball(restitution=1.)
    radius = np.sqrt(2*b.radius*.008-.008**2)
    results = []
    for delta in [-.00001,0.,.00001]:
        e = Impact([radius+delta,0.],[0.,0.,-8.],b)
        d,s = swept_distance(e)
        assert abs(d-delta)<1.e-12
        assert abs(s-.5)<1.e-7
        assert abs(court_margin(e,Court())-delta)<1.e-11
        results.append(str(call(d)))
    assert results==['IN','IN','OUT']


def test_corner_requires_common_point():
    # The patch intersects both supporting half-planes but misses the corner.
    e = Impact([.018,4.115+.018],[0.,0.,-8.],Ball(restitution=1.))
    assert swept_distance(e)[0]<0
    assert swept_distance(e,[0.,1.],4.115)[0]<0
    assert court_margin(e,Court())>0
    assert court_margin(e,Court(),True)<0


@pytest.mark.parametrize('bad',[dict(duration=-.1),dict(restitution=1.01),dict(friction=-.2),dict(radius=0.)])
def test_refuse_bad_physics(bad):
    with pytest.raises(ValueError):
        Ball(**bad)


def test_reject_unphysical_contact():
    with pytest.raises(ValueError):
        Impact([0.,0.],[12.,3.,44.],Ball())
    with pytest.raises(ValueError):
        Impact([0.,0.],[12.,3.,-44.],Ball())
    with pytest.raises(ValueError):
        Trajectory(0.,Impact([0.,0.],[12.,3.,-.1],Ball()))
