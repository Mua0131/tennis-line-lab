"""Observable packet time and physical exposure time are separate quantities."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np


def pts_midpoint(pts, epoch, timebase, exposure_s=0., stamp='midpoint'):
    """Subtract the epoch as integers before converting; support exact rational time bases."""
    if stamp not in ('start','midpoint','end') or exposure_s<0:
        raise ValueError('Invalid time semantics')
    if any(isinstance(v, (float,np.floating)) for v in (pts, epoch, *timebase)):
        raise TypeError('PTS and timebase must use integers or integer strings')
    num, den = (int(v) for v in timebase)
    if min(num,den)<=0:
        raise ValueError('Invalid time base')
    return float(Fraction((int(pts)-int(epoch))*num, den))+dict(start=.5,midpoint=0.,end=-.5)[stamp]*exposure_s


@dataclass(frozen=True)
class Clock:
    phase_s: float = 0.
    residual_s: float = 0.
    ppm: float = 0.
    jitter_sd_s: float = 0.
    row_delay_s: float = 0.
    row_reference: float = 0.
    jump_after_s: float = np.inf
    jump_s: float = 0.

    def times(self, triggers, rng, rows=None):
        """Positive residual = true minus nominal. Phase sets the physical trigger alone."""
        a = np.asarray(triggers,float)
        if self.jitter_sd_s<0 or not np.isfinite(a).all():
            raise ValueError('Bad trigger settings')
        nominal = a + self.phase_s - self.residual_s
        physical = a + self.phase_s + nominal*self.ppm*1e-6
        physical += np.where(a>=self.jump_after_s,self.jump_s,0.)
        if self.jitter_sd_s:
            physical += rng.normal(scale=self.jitter_sd_s, size=a.shape)
        if rows is not None:
            physical += self.row_delay_s*(np.asarray(rows)-self.row_reference)
        if not np.isfinite(physical).all() or not np.isfinite(nominal).all():
            raise ValueError('Non-finite clock')
        return nominal, physical

    def effective_row_time(self, base, trajectory, camera):
        """Approximate rolling shutter by the time of the projected center row."""
        if self.row_delay_s==0:
            return base
        t = base
        for _ in range(24):
            uv,_ = camera.project(trajectory.state(t)[0])
            u = base+self.row_delay_s*(uv[1]-self.row_reference)
            if abs(t-u)<1.e-11:
                return u
            t = u
        raise ValueError('Rolling-shutter center row did not converge')
