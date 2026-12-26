"""Independent, scaled finite differences for every handwritten smooth derivative."""
import numpy as np
from src.camera.projection import rig,brown,brown_jac,CAL_ORDER
from src.physics.impact import Ball,Impact


def check(name,fun,jac,scales,labels,opts,rng):
    mat = jac*np.asarray(scales)[None,:]
    # Individual columns plus joint directional derivatives.
    dirs = rng.normal(size=(3,len(scales)))
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    dirs = np.vstack([np.eye(len(scales)),dirs])
    truth = mat @ dirs.T
    labels = [*labels,'dir1','dir2','dir3']
    report = []
    for h in opts['fd_steps_scaled']:
        probes = []
        for step in h*dirs*scales:
            probes.append((fun(step)-fun(-step))/(2*h))
        numeric = np.stack(probes,axis=1)
        scale = np.maximum(abs(truth),abs(numeric))
        delta = abs(numeric-truth)
        ratio = delta/(opts['fd_atol']+opts['fd_rtol']*scale)
        row,col = np.unravel_index(ratio.argmax(),ratio.shape)
        report.append(dict(step=float(h),abs_max=float(delta.max()),
              rel_max_floor_1e_8=float((delta/np.maximum(1e-8,scale)).max()),
              worst=labels[col],output_dim=int(row),ratio=float(ratio.max())))
    steady = any(max(a['ratio'],b['ratio'])<1. for a,b in zip(report,report[1:]))
    if not steady:
        raise AssertionError((name,report))
    return dict(block=name,records=report,stable_pair=steady)


def run(cfg):
    rng = np.random.default_rng(1139)
    out = []
    for cam in rig(cfg,('A','B','C','D')):
        for j in range(4):
            p = rng.uniform([-.5,-2.8,.05],[.5,2.8,.95])
            v = rng.uniform([13.,-5.,-9.],[30.,5.,-4.])
            def f(step):
                return cam.perturb(step[4:]).project(p+step[:3]+step[3]*v)[0]
            scales = np.r_[np.ones(3),.01,[.1]*3,[.1]*3,[100.]*4,[.1]*5]
            out.append(check(f'project_{cam.name}_{j}',f,cam.jacobian(p,v),scales,
                             ['X','Y','Z','mid_s',*CAL_ORDER],cfg['acceptance'],rng))
            pt = rng.uniform(-.6,.6,size=2)
            def g(step):
                return brown(pt+step[:2],cam.dist+step[2:])
            out.append(check(f'brown_{cam.name}_{j}',g,np.column_stack(brown_jac(pt,cam.dist)),np.ones(7),
                             ['x','y',*CAL_ORDER[-5:]],cfg['acceptance'],rng))
    event = Impact([.01,1.],[17.,-2.,-7.],Ball())
    for s in [.03,.25,.6,.98]:
        def point(step):
            return event.state(s+step[0])[0]
        out.append(check(f'contact_v_{s}',point,event.state(s)[1][:,None]*event.ball.duration,np.ones(1),
                         ['fraction'],cfg['acceptance'],rng))
    return out
