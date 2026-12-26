"""Swept support distances in metres. Positive means wholly outside a straight line."""
import numpy as np
from scipy.optimize import minimize_scalar


def call(d_m, tol=1.e-12):
    d = np.asarray(d_m)
    if not np.isfinite(d).all() or tol < 0:
        raise ValueError('A finite reference is required')
    return np.where(d <= tol, 'IN', 'OUT')


def swept_distance(event, normal=(1., 0.), intercept=0., nodes=64):
    """Minimize the exact support over the contact interval, including both ends.

    s=sin(theta)^2 regularizes the square-root endpoints. Search every discrete
    local minimum, then refine its bracket. Return distance and minimizing fraction.
    """
    n = np.asarray(normal, float)
    if n.shape != (2,) or abs(np.linalg.norm(n)-1.)>1.e-12 or not np.isfinite(n).all():
        raise ValueError('Normal must be a unit vector')
    if nodes < 16 or not np.isfinite(intercept):
        raise ValueError('Invalid support search parameters')
    b = event.ball
    dim = event.v.shape[:-1]
    base = (event.q @ n - intercept).reshape(-1)
    v0, v1 = event.v.reshape(-1, 3), event.vo.reshape(-1, 3)
    extra = 4*b.shift * (event.axis.reshape(-1, 2) @ n)
    linear = b.duration * (v0[:, :2] @ n) + extra
    quad = .5*b.duration*((v1-v0)[:, :2] @ n) - extra
    z0, z1 = -v0[:, 2]*b.duration, v1[:, 2]*b.duration
    h = np.linalg.norm(n @ event.shape.reshape(-1, 2, 2), axis=-1)

    def value(s, ids):
        d = s*(1-s)*(z0[ids]*(1-s)+z1[ids]*s)
        return s*(linear[ids]+quad[ids]*s) - h[ids]*np.sqrt(np.maximum(d*(2*b.radius-d), 0.))

    theta = np.linspace(0., np.pi/2, nodes+1)
    grid = np.sin(theta)**2
    grid[-1] = 1.
    vals = value(grid[None, :], (slice(None), None))
    # Endpoints may be the closest sampled points even for interior optima.
    left = np.column_stack([np.full(len(base), np.inf), vals[:, :-1]])
    right = np.column_stack([vals[:, 1:], np.full(len(base), np.inf)])
    ids, col = np.nonzero((vals<=left) & (vals<=right))
    lo, hi = theta[np.maximum(col-1, 0)], theta[np.minimum(col+1, nodes)]
    ratio = (np.sqrt(5.)-1)/2
    m1, m2 = hi-ratio*(hi-lo), lo+ratio*(hi-lo)
    y1, y2 = value(np.sin(m1)**2, ids), value(np.sin(m2)**2, ids)
    for _ in range(36):
        first = y1 <= y2
        lo, hi = np.where(first, lo, m1), np.where(first, m2, hi)
        new = np.where(first, hi-ratio*(hi-lo), lo+ratio*(hi-lo))
        yn = value(np.sin(new)**2, ids)
        m1, m2 = np.where(first, new, m2), np.where(first, m1, new)
        y1, y2 = np.where(first, yn, y2), np.where(first, y1, yn)
    s = np.sin(.5*(lo+hi))**2
    ys = value(s, ids)
    keep = vals[ids, col] < ys
    ys, s = np.where(keep, vals[ids, col], ys), np.where(keep, grid[col], s)
    # Sort by event, value and fraction to break numerical ties deterministically.
    rank = np.lexsort((s, ys, ids))
    best = rank[np.r_[True, np.diff(ids[rank])!=0]]
    return (base+ys[best]).reshape(dim), s[best].reshape(dim)


def court_margin(event, court, doubles=False, nodes=256):
    """One event, any corner. Test intersection with the SAME point of a closed court.

    Transform a rectangle by the inverse of the constant unit shape matrix.
    Compare the min segment distance to the changing scalar radius. The margin is
    in transformed coordinates; its sign, not its magnitude, is used at corners.
    """
    if event.v.ndim != 1:
        raise ValueError('One contact event required')
    low, high = court.bounds(doubles)
    corners = np.array([low, [low[0],high[1]], high, [high[0],low[1]]])
    im = np.linalg.inv(event.shape)
    edges = (np.roll(corners, -1, axis=0)-corners) @ im.T
    lengths2 = (edges*edges).sum(axis=1)

    def f(s):
        centers, _ = event.ellipse_at(s)
        rel = (corners-centers[..., None, :]) @ im.T
        u = np.clip(-(rel*edges).sum(axis=-1)/lengths2, 0., 1.)
        d = np.linalg.norm(rel+u[..., None]*edges, axis=-1).min(axis=-1)
        return np.where(court.contains(centers, doubles), 0., d)-event.radius(s)

    grid = np.sin(np.linspace(0., np.pi/2, nodes+1))**2
    vals = f(grid)
    best = vals.min()
    for j in np.nonzero((vals <= np.r_[np.inf, vals[:-1]]) & (vals <= np.r_[vals[1:], np.inf]))[0]:
        sol = minimize_scalar(f, bounds=(grid[max(0,j-1)], grid[min(nodes,j+1)]),
                              method='bounded', options={'xatol':1.e-14})
        best = min(best, sol.fun)
    return float(best)
