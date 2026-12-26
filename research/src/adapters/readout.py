"""Frozen L0 algebra on canonical projection matrices. No contact labels or simulator fields."""
from dataclasses import dataclass
import numpy as np
from .l0_frozen import fit_state
from ..physics.impact import Impact, Ball, compression_max
from ..physics.footprint import swept_distance


@dataclass(frozen=True)
class Readout:
    ball: Ball
    horizon: float = .15
    nodes: int = 64


def canonical(matrices):
    p = np.asarray(matrices,float)
    if p.ndim!=3 or p.shape[1:]!=(3,4) or not np.isfinite(p).all():
        raise ValueError('Expected finite projection matrices')
    scale = np.linalg.norm(p[:,2,:3],axis=1)*np.sign(np.linalg.det(p[:,:,:3]))
    if np.any(scale==0):
        raise ValueError('Degenerate projection matrix')
    return p/scale[:,None,None]


@dataclass
class Prediction:
    q: np.ndarray
    tb: np.ndarray
    v: np.ndarray
    vo_proxy: np.ndarray
    edge: np.ndarray
    valid: np.ndarray
    status: np.ndarray
    residual: np.ndarray


def predict(matrices,times,uv,spec):
    """Input whitelist: canonical K[R|-RC], public timestamps, pinhole pixels, fixed priors.

    Invalid rows are retained. Missing points invalidate this L0 batch member only.
    The contact decoder gets only predicted q,v and a common frozen approximation.
    """
    P = canonical(matrices)
    t = np.asarray(times,float)
    b = spec.ball
    n = len(uv)
    if (t.shape != uv.shape[1:3] or len(P)!=len(t) or not np.isfinite(t).all() or
            uv.shape[-1]!=2 or spec.horizon<=0):
        raise ValueError('Bad exposure geometry')
    available = np.isfinite(uv).all(axis=(1,2,3))
    state = np.zeros((n,6))
    ok = np.zeros(n,dtype=bool)
    if available.any():
        state[available],ok[available] = fit_state(P,t,uv[available],b.g)
    z,vz = state[:,2],state[:,5]
    disc = vz**2+2*b.g*(z-b.radius)
    tb = (vz+np.sqrt(np.maximum(0.,disc)))/b.g
    q = state[:,:2]+state[:,3:5]*tb[:,None]
    v = state[:,3:].copy()
    v[:,2] -= b.g*tb
    status = np.select([~available,~ok,disc<=0,tb<t.max(),tb>t.max()+spec.horizon],
                       ['missing','rank','no_root','past','horizon'],default='ok')
    dt = t[None,:,:,None]
    xyz = state[:,None,None,:3]+state[:,None,None,3:]*dt
    xyz[...,2] -= .5*b.g*t**2
    cam = np.einsum('cij,ncfj->ncfi',P[:,:,:3],xyz)+P[None,:,None,:,3]
    safe = (cam[...,2]>1.e-10).all(axis=(1,2))
    status[(status=='ok') & ~safe] = 'depth'
    resid = np.divide(cam[...,:2],cam[...,2:],out=np.full_like(uv,np.nan,dtype=float),
                      where=cam[...,2:]>1.e-10)-uv
    valid = status=='ok'
    event_ok = np.zeros(n,dtype=bool)
    vz = v[valid,2]
    event_ok[valid] = compression_max(vz,-b.restitution*vz,b.duration)<b.radius
    status[valid & ~event_ok] = 'decoder'
    edge = np.full(n,np.nan)
    vo = np.full_like(v,np.nan)
    if event_ok.any():
        contact = Impact(q[event_ok],v[event_ok],b)
        edge[event_ok] = swept_distance(contact,nodes=spec.nodes)[0]
        vo[event_ok] = contact.vo
    for a in (q,tb,v,resid):
        a[~valid] = np.nan
    return Prediction(q,tb,v,vo,edge,valid,status,resid)
