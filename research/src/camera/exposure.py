"""Centroid of projected centers under a rectangular shutter with piecewise visibility."""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Exposure:
    status: str
    centroid: np.ndarray | None
    moment: np.ndarray | None
    direction: np.ndarray | None
    length: float
    visibility: float


@lru_cache(maxsize=16)
def legendre(order):
    if order<2:
        raise ValueError('At least two shutter nodes required')
    return np.polynomial.legendre.leggauss(order)


def shutter_nodes(mid, duration, events, blocks=(), order=10):
    """Return true node times, shutter masses before occlusion, and transmission."""
    if duration<0 or not np.isfinite([mid,duration]).all():
        raise ValueError('Invalid shutter')
    bounds = [mid-duration*.5,mid+duration*.5]
    for a,b,w in blocks:
        if not (a<b and 0<=w<=1):
            raise ValueError('Expected [start,stop) and transmission in [0,1]')
    if duration == 0:
        t, mass = np.array([mid]), np.ones(1)
    else:
        breaks = list(events)+[u for x in blocks for u in x[:2]]
        knots = np.unique([*bounds,*[u for u in breaks if bounds[0]<u<bounds[1]]])
        half = .5*np.diff(knots)[:,None]
        if half.size==0:
            raise ValueError('Exposure below floating-point resolution')
        x, wt = legendre(order)
        t = (knots[:-1,None]+half*(1+x)).ravel()
        mass = (wt*half/duration).ravel()
        mass /= mass.sum()
    trans = np.ones_like(t)
    for a,b,w in blocks:
        trans[(t>=a)&(t<b)] *= w
    return t, mass, trans


def integrate(cam, trajectory, mid, duration, blocks=(), order=10):
    times, mass, trans = shutter_nodes(mid,duration,[trajectory.tb,trajectory.te],blocks,order)
    pixels, valid = cam.project(trajectory.state(times)[0])
    wt = mass * trans * valid
    visible = float(np.clip(wt.sum(),0.,1.))
    if not (wt>0).any():
        if not valid.any():
            status = 'outside_fov' if np.isfinite(pixels).all() else 'behind'
        else:
            status = 'occluded'
        return Exposure(status,None,None,None,0.,0.)
    good = wt>0
    points = pixels[good]
    weights = wt[good]/wt.sum()
    center = weights@points
    delta = points-center
    moment = (delta.T * weights)@delta
    values, vecs = np.linalg.eigh(moment)
    axis = vecs[:,-1]
    chronological = (weights*(times[good]-mid))@delta
    if axis@chronological < 0:
        axis = -axis
    if values[-1] < 1.e-20:
        axis = np.array([1.,0.])
        length = 0.
    else:
        length = float(np.sqrt(12*max(0.,values[-1]-values[0])))
    return Exposure('visible',center,moment,axis,length,visible)
