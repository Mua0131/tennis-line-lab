"""Event-resolved trajectory and an independent vectorised pre-contact sampler."""
import numpy as np
from scipy.integrate import solve_ivp
from .impact import Impact


def acceleration(v, w, ball):
    rel = np.asarray(v) - ball.wind
    speed = np.linalg.norm(rel, axis=-1, keepdims=True)
    force = -ball.cd*speed*rel
    if ball.cl:
        axis = np.cross(w, rel)
        mag = np.linalg.norm(axis, axis=-1, keepdims=True)
        force += ball.cl*speed**2 * np.divide(axis, mag, out=np.zeros_like(axis), where=mag>1.e-14)
    return force * (ball.rho*np.pi*ball.radius**2/(2*ball.mass)) - [0.,0.,ball.g]


def _arc(p, v, spin, ball, t0, t1, landing=False, rtol=2.e-12):
    def rhs(t, state):
        return np.r_[state[3:], acceleration(state[3:], spin, ball)]
    def ground(t, state):
        return state[2]-ball.radius
    ground.direction = -1
    ground.terminal = True
    sol = solve_ivp(rhs, (t0, t1), np.r_[p,v], method='DOP853', rtol=rtol,
                    atol=rtol*.02, dense_output=True, events=ground if landing else None)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


class Trajectory:
    """Single-touch time domain. Both flying branches and the contact join continuously."""
    def __init__(self, tb, event, start=-.15, stop=.15, rtol=2.e-12):
        if event.v.ndim!=1:
            raise ValueError('One impact per trajectory')
        self.event, self.tb, self.te = event, tb, tb+event.ball.duration
        self.start, self.stop, self.rtol = start, stop, rtol
        if not start < tb < self.te < stop:
            raise ValueError('Require two nonempty flying branches')
        p0, v0, w0 = event.state(0.)
        p1, v1, w1 = event.state(1.)
        self._left = _arc(p0, v0, w0, event.ball, tb, start, rtol=rtol)
        self._right = _arc(p1, v1, w1, event.ball, self.te, stop, True, rtol)
        if self._left.y[2,-1] <= event.ball.radius or self._right.t_events[0].size:
            raise ValueError('Window contains another ground contact')

    @classmethod
    def from_launch(cls, p, v, omega, ball, t0, limit, post=.10):
        if p[2] <= ball.radius or limit <= t0:
            raise ValueError('Launch must be airborne')
        sol = _arc(p, v, omega, ball, t0, limit, True)
        if not len(sol.t_events[0]):
            raise ValueError('No downward crossing in the requested window')
        tb = float(sol.t_events[0][0])
        x = sol.y_events[0][0]
        return cls(tb, Impact(x[:2], x[3:], ball, omega), t0, tb+ball.duration+post)

    def state(self, t):
        times = np.asarray(t, float)
        if not np.isfinite(times).all() or np.any((times<self.start)|(times>self.stop)):
            raise ValueError('Invalid time or extrapolation outside the trajectory')
        a = times.ravel()
        states = np.empty((len(a),9))
        for mask, sol, spin in [(a<self.tb, self._left, self.event.omega),
                                (a>self.te, self._right, self.event.wo)]:
            if mask.any():
                states[mask,:6] = sol.sol(a[mask]).T
                states[mask,6:] = spin
        contact = (a>=self.tb)&(a<=self.te)
        if contact.any():
            s = np.clip((a[contact]-self.tb)/self.event.ball.duration, 0., 1.)
            states[contact] = np.concatenate(self.event.state(s),axis=-1)
        state = states.reshape(times.shape+(9,))
        return state[..., :3], state[...,3:6], state[...,6:]


class Incoming:
    """Batch pre-contact states. RK4 from each impact plus cubic Hermite interpolation.

    A matched zero-drag/no-lift case uses the exact gravity solution. Timing sweeps
    never integrate across a bounce. The general DOP853 solver is the reference.
    """
    def __init__(self, q, v, tb, ball, spin=(0.,0.,0.), max_history=.18, step=1/1200):
        self.v, self.tb, self.b, self.step = np.asarray(v), np.asarray(tb), ball, step
        self.p = np.column_stack([q, np.full(len(tb), ball.radius)])
        if step<=0 or max_history<=0 or np.any(self.v[:,2]>=0):
            raise ValueError('Invalid incoming branch')
        self.max_history = max_history
        self.grid = None
        if ball.cd or ball.cl:
            h = -step
            self.grid = np.empty((int(np.ceil(max_history/step))+2, len(tb), 6))
            self.grid[0] = np.c_[self.p,self.v]
            def f(y):
                return np.column_stack([y[:,3:], acceleration(y[:,3:], spin, ball)])
            for i in range(len(self.grid)-1):
                y = self.grid[i]
                k1 = f(y)
                k2 = f(y+h*.5*k1)
                k3 = f(y+h*.5*k2)
                k4 = f(y+h*k3)
                self.grid[i+1] = y+h/6*(k1+2*k2+2*k3+k4)

    def positions(self, time):
        t = np.asarray(time, float)
        if t.ndim!=1:
            raise ValueError('Expected shared time vector')
        dt = t[None,:]-self.tb[:,None]
        if not np.isfinite(dt).all() or np.any(dt>=0) or np.any(dt < -self.max_history):
            raise ValueError('All sample times must lie on the stored incoming arc')
        if self.grid is None:
            p = self.p[:,None]+dt[...,None]*self.v[:,None]
            p[...,2] -= .5*self.b.g*dt**2
            return p
        a = -dt/self.step
        j = np.floor(a).astype(int)
        s = (a-j)[...,None]
        i = np.arange(len(self.tb))[:,None]
        p, q = self.grid[j,i], self.grid[j+1,i]
        return ((1+2*s)*(1-s)**2*p[...,:3]+(3-2*s)*s*s*q[...,:3]
                - self.step*(s*(1-s)**2*p[...,3:]-s*s*(1-s)*q[...,3:]))
