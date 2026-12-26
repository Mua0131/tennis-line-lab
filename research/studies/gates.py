"""Numerical admission suite. Only deterministic fixtures and the gate namespace are accessed."""
from dataclasses import replace
from pathlib import Path
import numpy as np
from src.physics.impact import Impact,Ball
from src.physics.flight import Trajectory
from src.physics.footprint import swept_distance
from src.camera.projection import Camera
from src.joint.dynamics import R,K,T,CD,state,make_chart
from src.joint.engine import registry,estimate
from src.acquisition.panel import SEEDS,draws,panel,session_ids,ROLES,Public,CAMERAS,rig
from src.acquisition.render import dense,NT,point,exposure
from .derivatives import differential,check_schur
from .ledger import put,write_rows,receipt,digest,now,log,PLAN

METHODS=['B1raw','B1','B2','B2clock','B3fixed','B3matched','Ours']


def reference_controls(n=12):
    d=draws(2,'gate',112,SEEDS[0],n)
    p,h=panel(d,4,ideal=True,integrated=True)
    records=[]
    for i,g in enumerate(h.g):
        event=Impact(g[:2],g[3:6],Ball())
        track=Trajectory(g[2],event)
        t=np.r_[np.linspace(-.115,.115,131),g[2]+[0.,.0001,.002,.003999,.004]]
        P,V,_=track.state(t)
        b=np.empty((2,NT,6));dense(g,b)
        z=np.empty(9);c=np.empty((3,3,K+1))
        assert make_chart(g[:9],False,CD,z,c)
        rk=np.array([point(b,g,a) for a in t])
        q=np.array([state(c,a-g[2],T) for a in t])
        aa=rig(CAMERAS)
        c0=aa[i%4]
        cam=Camera('sensor',(1920,1080),c0[12:16],c0[:9].reshape(3,3),c0[9:12],c0[16:])
        dt=.002
        ctr=g[2]+(.00025 if i%2==0 else .0037)
        truth=cam.project(track.state(ctr+dt*((np.arange(8192)+.5)/8192-.5))[0])[0].mean(0)
        est=np.array(exposure(b,g,c0,ctr,dt)[:2])
        records.append(dict(case=i,rk_mm=1000*np.max(np.linalg.norm(rk-P,axis=1)),
            jet_mm=1000*np.max(np.linalg.norm(q[:,:3]-P,axis=1)),jet_v=np.max(abs(q[:,3:]-V)),
            edge_mm=abs(float(swept_distance(event)[0])-g[15])*1000,
            exposure_px=float(max(abs(est-truth)))))
    for r in records:
        assert max(r[k] for k in r if k!='case')<.0002,r
    return records


def linear_fixture(d,m):
    p,h=panel(d,m,ideal=True,sync=True,tb=0.)
    g=h.g
    t=p.time[:,0,:,None]
    q=np.column_stack((g[:,:2],np.full(len(g),R)))
    pts=q[:,None,:]+t*np.where(t<=0,g[:,None,3:6],g[:,None,6:9])
    px=np.zeros_like(p.u)
    for i,c in enumerate(rig(CAMERAS[:m])):
        a=Camera(str(i),(1920,1080),c[12:16],c[:9].reshape(3,3),c[9:12],c[16:])
        uv,valid=a.project(pts)
        assert valid.all()
        px[:,i]=uv
    return replace(p,u=px),h


def check_reconstruction(n,out=None,fitted=None):
    results=[]
    for s in SEEDS:
        d=draws(2,'gate',111,s,n)
        for m in [2,3,4]:
            for case,kw in [('linear',{}),('sync',dict(sync=True)),('asynchronous',{}),
                            ('shutter',dict(integrated=True)),('past',{})]:
                p,h=linear_fixture(d,m) if case=='linear' else panel(d,m,ideal=True,**kw)
                names=['B1raw'] if case=='linear' else (['Ours'] if case=='shutter' else METHODS)
                for name in names:
                    a=replace(registry(name),past=case=='past',exact=True)
                    if fitted:
                        a=a.tuned(fitted['chosen']['B3' if a.graph else 'Ours'])
                    pred=estimate(p,a)
                    err=np.linalg.norm(h.g[:,:2]-pred.z[:,:2],axis=-1)*1000
                    rejected=int((~pred.ok).sum())
                    scope=name!='B1raw' or case=='linear'
                    row=dict(seed=s,case=case,method=name,cameras=m,n=n,invalid=rejected,
                             median_mm=float(np.median(err[pred.ok])) if pred.ok.any() else 'NA',
                             max_mm=float(err[pred.ok].max()) if pred.ok.any() else 'NA',
                             required=int(scope),passed=int(not rejected and err.max()<.1))
                    results.append(row)
                    if scope and not row['passed']:raise RuntimeError(row)
            if out:print('gate',s,m,'views checked',flush=True)
    if out:write_rows(out/'ideal.csv',results)
    return results


def separated(n=8):
    arrays=[session_ids(i,r,100,s,0,n) for i in [2,3,4] for r in ROLES for s in SEEDS]
    x=np.concatenate(arrays)
    assert len(np.unique(x))==len(x)
    return len(x)


def blind_check(folder):
    p,h=panel(draws(2,'gate',113,SEEDS[1],24),3)
    p.save(folder/'public.npz')
    np.savez(folder/'private.npz',**h.arrays())
    a=estimate(Public.read(folder/'public.npz'),registry('Ours'))
    a.save(folder/'first.npz')
    shuffled={k:v[::-1].copy() for k,v in h.arrays().items()}
    np.savez(folder/'permutation.npz',**shuffled)
    h.g[:]=-100.
    b=estimate(Public.read(folder/'public.npz'),registry('Ours'))
    b.save(folder/'repeat.npz')
    assert digest(folder/'first.npz')==digest(folder/'repeat.npz')
    record=p.arrays()
    for key in ('tb','q','v','true_camera','ideal_covariance','true_delta','contact','label','split','occlusion_cause'):
        buf=folder/'poison.npz'
        np.savez(buf,**record,**{key:np.zeros(24)})
        try:Public.read(buf)
        except ValueError:continue
        raise AssertionError(key)
    return dict(permuted_prediction_sha=digest(folder/'repeat.npz'),rejected_keys=10,disjoint_keys=separated())


def transformations():
    p,h=panel(draws(2,'gate',114,SEEDS[0],48),4,ideal=True)
    a=registry('Ours')
    x=estimate(p,a);y=estimate(p.order([2,3,0,1]),a)
    shift=.0031
    z=estimate(replace(p,time=p.time+shift),a)
    assert x.ok.all() and y.ok.all() and z.ok.all()
    e=np.max(abs(x.z[:,:2]-y.z[:,:2]))*1000
    dt=np.max(abs(z.z[:,2]-x.z[:,2]-shift))*1000
    dq=np.max(abs(x.z[:,:2]-z.z[:,:2]))*1000
    # Projective gauge changes only the homogeneous scale, including negative scales.
    cam=rig(CAMERAS)[0]
    A=Camera('A',(1920,1080),cam[12:16],cam[:9].reshape(3,3),cam[9:12],cam[16:])
    q=np.column_stack((h.g[:,:2],np.full(48,R),np.ones(48)))
    def pin(P):
        a=q@P.T
        return a[:,:2]/a[:,2:3]
    scale=float(np.max(abs(pin(A.P)-pin(-7.144*A.P))))
    assert max(e,dt,dq,scale)<.001
    return dict(permutation_mm=e,clock_origin_ms=dt,clock_origin_mm=dq,projective_scale_px=scale)


def run(folder):
    folder.mkdir(exist_ok=False,parents=True)
    records=reference_controls(64)
    write_rows(folder/'physics.csv',records)
    deriv=differential();put(folder/'jacobians.json',deriv)
    schur=check_schur();write_rows(folder/'schur.csv',schur)
    transforms=transformations()
    leak=blind_check(folder)
    rows=check_reconstruction(PLAN['gate']['per_seed'],folder)
    required=[a for a in rows if a['required']]
    raw=[a for a in rows if not a['required']]
    d=dict(accepted_at=now(),G0=True,G1=True,G2=True,G3=True,G5=True,
           numerical_reads=sum(a['n'] for a in required),max_mm=max(a['max_mm'] for a in required),
           diagnostic_raw_fails=sum(1-a['passed'] for a in raw),
           derivative_blocks=len(deriv),steps=4,linear_solves=len(schur),
           convergence={k:max(r[k] for r in records) for k in records[0] if k!='case'},
           invariance=transforms,isolation=leak,scope='Matched gates. B1raw curved panel is a failed diagnostic.')
    put(folder/'gate.json',d)
    receipt(folder,'proof.json')
    print(d,flush=True)
    return d


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
