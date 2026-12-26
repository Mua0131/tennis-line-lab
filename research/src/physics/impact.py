"""Finite contact proxy. Moments in SI. No material constants are inferred from match data."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Ball:
    radius: float = .0335
    mass: float = .0577
    g: float = 9.81
    rho: float = 1.20
    cd: float = .507
    cl: float = 0.
    wind: tuple = (0., 0., 0.)
    duration: float = .004
    restitution: float = .75
    friction: float = .35
    inertia_ratio: float = 2/3
    ellipse: tuple = (1., 1.)
    shift: float = 0.

    def __post_init__(self):
        scalars = [self.radius, self.mass, self.g, self.rho, self.cd, self.cl, self.duration,
                   self.restitution, self.friction, self.inertia_ratio, self.shift, *self.wind, *self.ellipse]
        if len(self.wind) != 3 or len(self.ellipse) != 2 or not np.isfinite(scalars).all():
            raise ValueError('Invalid ball or air parameters')
        if min(self.radius, self.mass, self.duration, self.g, self.inertia_ratio, *self.ellipse) <= 0:
            raise ValueError('Positive scales required')
        if min(self.friction, self.rho, self.cd, self.cl) < 0 or not 0 < self.restitution <= 1:
            raise ValueError('Invalid dissipation parameters')

    @classmethod
    def from_config(cls, cfg):
        d = cfg['controls']['synthetic_reference']
        return cls(radius=d['radius_m'], mass=d['mass_kg'], g=d['g_mps2'], rho=d['air_density_kgpm3'],
                   cd=d['drag_cd'], wind=tuple(d['nominal_wind_mps']), duration=d['contact_ms']*.001,
                   restitution=d['normal_restitution'], friction=d['impact_friction'],
                   ellipse=tuple(d['ellipse_multipliers']), shift=d['asymmetric_shift_mm']*.001)

    @property
    def inertia(self):
        return self.inertia_ratio * self.mass * self.radius**2


def bounce(v_in, omega, ball):
    """Isolated impact approximation with capped sliding/rolling impulse."""
    v, w = np.broadcast_arrays(np.asarray(v_in, float), np.asarray(omega, float))
    if v.shape[-1:] != (3,) or np.any(v[..., 2] >= 0) or not np.isfinite(v+w).all():
        raise ValueError('Expected finite, descending incident state')
    arm = np.array([0., 0., -ball.radius])
    slip = (v + np.cross(w, arm))[..., :2]
    ns = np.linalg.norm(slip, axis=-1)
    jn = -ball.mass * (1 + ball.restitution) * v[..., 2]
    meff = 1 / (1/ball.mass + ball.radius**2/ball.inertia)
    mag = np.minimum(ball.friction * jn, meff * ns)
    jt = -slip * (mag / np.maximum(ns, 1.e-30))[..., None]
    impulse = np.concatenate([jt, jn[..., None]], axis=-1)
    return v + impulse/ball.mass, w + np.cross(arm, impulse)/ball.inertia, impulse


def compression_max(vz_in, vz_out, duration):
    """Maximum of the contact Hermite cubic, using the cancellation-free stationary root."""
    a, b = -np.asarray(vz_in), np.asarray(vz_out)
    s = a / (2*a - b + np.sqrt(a*a - a*b + b*b))
    return duration*s*(1-s)*(a*(1-s)+b*s)


class Impact:
    """Arrays of events. One contact slice is evaluated at broadcast-compatible fraction s."""
    def __init__(self, q, v, ball, spin=(0., 0., 0.)):
        self.ball = ball
        self.v, self.omega = np.broadcast_arrays(np.asarray(v, float), np.asarray(spin, float))
        self.q = np.broadcast_to(np.asarray(q, float), self.v.shape[:-1]+(2,))
        self.vo, self.wo, self.impulse = bounce(self.v, self.omega, ball)
        if not np.all(np.isfinite(self.q)):
            raise ValueError('Invalid contact center')
        if np.any(compression_max(self.v[..., 2], self.vo[..., 2], ball.duration) >= ball.radius):
            raise ValueError('Compression beyond the model domain')
        slip = (self.v+np.cross(self.omega, [0., 0., -ball.radius]))[..., :2]
        axis = np.where(np.linalg.norm(slip, axis=-1, keepdims=True)>1e-10, slip, self.v[..., :2])
        length = np.linalg.norm(axis, axis=-1, keepdims=True)
        self.axis = np.where(length>1e-10, axis/np.maximum(length, 1e-10), [1., 0.])
        self.other = np.stack([-self.axis[..., 1], self.axis[..., 0]], axis=-1)
        self.shape = np.stack([self.axis*ball.ellipse[0], self.other*ball.ellipse[1]], axis=-1)

    def compression(self, s):
        return self.ball.duration*s*(1-s)*(-self.v[..., 2]*(1-s)+self.vo[..., 2]*s)

    def radius(self, s):
        d = self.compression(s)
        return np.sqrt(np.maximum(d*(2*self.ball.radius-d), 0.))

    def xy(self, s):
        s = np.asarray(s, float)
        return self.q + self.ball.duration * s[..., None] * (
            self.v[..., :2] + .5*s[..., None]*(self.vo-self.v)[..., :2])

    def state(self, s):
        s = np.asarray(s, float)
        if np.any((s < 0) | (s > 1)):
            raise ValueError('Contact fraction outside [0,1]')
        a, b = -self.v[..., 2], self.vo[..., 2]
        vz = -a*(1-4*s+3*s*s) - b*(2*s-3*s*s)
        v = self.v+s[..., None]*(self.vo-self.v)
        v[..., 2] = vz
        p = np.concatenate([self.xy(s), (self.ball.radius-self.compression(s))[..., None]], axis=-1)
        return p, v, self.omega+s[..., None]*(self.wo-self.omega)

    def ellipse_at(self, s):
        s = np.asarray(s, float)
        if np.any((s<0)|(s>1)):
            raise ValueError('Contact fraction outside [0,1]')
        c = self.xy(s)+(4*s*(1-s)*self.ball.shift)[..., None]*self.axis
        return c, self.shape*self.radius(s)[..., None, None]
