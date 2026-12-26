import cv2
import numpy as np
import pytest
from src.camera.projection import Camera,rig,cal_covariance
from src.camera.clock import Clock,pts_midpoint
from src.camera.exposure import integrate,shutter_nodes
from src.simulation.detector import Detector


def test_opencv_and_inverse(cfg):
    p = np.random.default_rng(901).uniform([-.4,-3.,.03],[.4,3.,2.],(250,3))
    for cam in rig(cfg,('A','B','C','D')):
        xy,_ = cam.project(p)
        ref = cv2.projectPoints(p,cv2.Rodrigues(cam.R)[0],-cam.R@cam.C,cam.K,cam.dist)[0][:,0,:]
        assert np.max(abs(ref-xy))<1e-9
        assert np.linalg.norm(cam.P@np.r_[cam.C,1.])<1e-9
        ideal = np.c_[p,np.ones(len(p))]@cam.P.T
        ideal = ideal[:,:2]/ideal[:,2:]
        assert np.max(abs(ideal-np.stack([cam.undistort(x) for x in xy])))<1e-8
        assert np.max(abs(cam.R@cam.R.T-np.eye(3)))<1e-12


def test_cropping(cfg):
    cam = rig(cfg)[0]
    co = cal_covariance(cam,cfg)
    small,newcov = cam.crop_resize([200,80],[1400,900],[700,450],co)
    p = np.array([.01,1.,.1])
    expected = (cam.project(p)[0]-[200,80]+.5)/2-.5
    assert np.allclose(small.project(p)[0],expected)
    assert np.allclose(co[6:10,6:10]/4,newcov[6:10,6:10])
    with pytest.raises(ValueError):
        cam.crop_resize([1800,0],[140,150],[70,75])


def test_invalid_geometry(cfg):
    cam = rig(cfg)[0]
    uv,valid = cam.project(np.stack([cam.C,cam.C-cam.R[2],cam.C+cam.R[2]+cam.R[0]*100]))
    assert not valid.any()
    assert np.isnan(uv[:2]).all() and np.isfinite(uv[-1]).all()
    with pytest.raises(ValueError):
        Camera.look_at('test',[100,100],[50,50,50,50],[0.,0.,0.],[0.,0.,1.])


def test_camera_clock_offset_drift_and_jump():
    ticks = np.array([-.1,0.,.1])
    n,t = Clock(.002,.001,50.,row_delay_s=1e-6,row_reference=100.,jump_after_s=.1,jump_s=-.004).times(
        ticks,None,rows=[100,200,100])
    assert np.allclose(n,ticks+.001)
    assert np.max(abs(t-n-(.001+50e-6*n+np.array([0.,1e-4,-.004]))))<1e-13
    epoch = 1_900_000_000_000_000_000
    assert pts_midpoint(str(epoch+1),str(epoch),(1,10**9))==1e-9
    assert pts_midpoint(1,0,(1,1000),.002,'start')==.002
    assert pts_midpoint(1,0,(1,1000),.002,'end')==0.
    with pytest.raises(TypeError):
        pts_midpoint(float(epoch),0,(1,10**9))


def test_row_iteration(cfg,flight):
    c = Clock(row_delay_s=5.e-6,row_reference=540.)
    cam = rig(cfg)[0]
    t = c.effective_row_time(.002,flight,cam)
    row = cam.project(flight.state(t)[0])[0][1]
    assert abs(t-.002-c.row_delay_s*(row-540))<1e-11


def test_overlap_integral(cfg,flight):
    cam = rig(cfg)[0]
    mid = (flight.tb+flight.te)/2
    r = integrate(cam,flight,mid,0.)
    assert r.length==0. and np.allclose(r.centroid,cam.project(flight.state(mid)[0])[0])
    rev = integrate(cam,flight,mid,.012,[(mid-.003,mid+.002,.25)])
    assert rev.visibility==pytest.approx((7+5*.25)/12)
    tt = mid+np.arange(-11999,12000,2)*.5e-6
    path = cam.project(flight.state(tt)[0])[0]
    weights = np.where((tt>=mid-.003)&(tt<mid+.002),.25,1.)
    assert np.max(abs(rev.centroid-np.average(path,weights=weights,axis=0)))<2e-6
    assert integrate(cam,flight,mid,.012,[(-1.,1.,0.)]).status=='occluded'
    with pytest.raises(ValueError):
        shutter_nodes(0.,-.01,[])


def test_blur_covariance_and_bias(cfg,flight):
    cam = rig(cfg)[0]
    image = integrate(cam,flight,-.03,.002)
    detector = Detector(bias_fraction=-.15)
    mu,L = detector.noise(image)
    assert image.length>1.
    assert np.allclose(mu,-.15*image.length*image.direction)
    eig,vec = np.linalg.eigh(L@L.T)
    assert abs(vec[:,-1]@image.direction)>1-1e-12
    assert abs(eig[1]-eig[0]-.25*image.length**2/12)<1.e-12
    z = np.random.default_rng(8327).normal(size=(20000,5))
    draws = z[:,:2]@L.T
    assert np.linalg.norm(np.cov(draws.T)-L@L.T)/np.linalg.norm(L@L.T)<.04
    x,diag = detector.observe(image,z[1],.9,cam.wh)
    assert x['valid'] and not np.allclose(diag['noise_cov'],[[x['cov_uu'],x['cov_uv']],[x['cov_uv'],x['cov_vv']]])
    assert detector.observe(image,z[0],0.,cam.wh)[0]['reason']=='missed'
