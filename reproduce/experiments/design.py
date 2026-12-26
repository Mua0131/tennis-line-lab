"""Frozen L0 timing contrasts. S and T use the same nominal trigger samples."""
from dataclasses import dataclass,replace
from itertools import product
import numpy as np

from src.camera.projection import rig
from src.physics.impact import Ball
from src.adapters.readout import Readout


@dataclass(frozen=True)
class Cell:
    panel: str
    fps: int
    sigma_px: int
    slot: int
    delay_s: float
    nframes: int

    @property
    def cell_id(self):
        return f'{self.panel}_{self.fps}_{self.sigma_px}_{self.slot}'

    @property
    def ref_id(self):
        return replace(self,slot=0,delay_s=0.).cell_id

    def a_time(self):
        return np.arange(1-self.nframes,1)/self.fps

    def times(self,how):
        t = self.a_time()
        shift = dict(index=0.,known=self.delay_s,tag=-self.delay_s,physical=self.delay_s,sync=0.)[how]
        return np.stack([t,t+shift])


def cells(cfg):
    inputs = cfg['controls']['p1_match']
    opts = inputs['supplementary']
    for family,f,sigma in product(['main',*cfg['study']['extensions']],inputs['fps'],inputs['sigma_px']):
        n = 1 + int(round(-f*inputs['time_A_ms'][0]/1000))
        if family=='eight':
            n = opts['fixed_frames']
        delays = np.asarray(inputs['frame_offsets'],float)/f
        if family=='milliseconds':
            delays = np.asarray(opts['same_ms'],float)*.001
        elif family=='negative':
            delays *= -1.
        for j,offset in enumerate(delays):
            if offset >= inputs['forecast_ms'][0]*.001:
                raise ValueError('Exposure could cross first contact')
            yield Cell(family,f,sigma,j,float(offset),n)


def public_readout(cfg):
    m = cfg['controls']['p1_match']
    s = cfg['study']
    ball = replace(Ball.from_config(cfg),g=m['gravity_mps2'],radius=m['radius_m'],cd=m['drag_cd'])
    return Readout(ball,s['horizon_s'],s['support_nodes'])


def camera_pair(cfg):
    return rig(cfg, ('A','B'),distorted=False)


def clean_pixels(cameras,incoming,cell):
    """Project the actual B exposure. No relabeling or re-pairing after shifts."""
    xy, visible = [],[]
    for cam,t in zip(cameras,cell.times('physical')):
        p,valid = cam.project(incoming.positions(t))
        xy.append(p)
        visible.append(valid)
    return np.stack(xy,axis=1),np.stack(visible,axis=1)


def noisy_pixels(cameras, clean, visible, cell, noise, hz):
    ticks = np.rint(-cell.a_time()*hz).astype(int)
    if not np.allclose(ticks,-cell.a_time()*hz,atol=1e-11,rtol=0.):
        raise ValueError('Incommensurate acquisition ticks')
    uv = clean + cell.sigma_px*noise[:,:,ticks,:]
    for i,c in enumerate(cameras):
        use = visible[:,i]&np.all((uv[:,i]>=-.5)&(uv[:,i]<np.asarray(c.wh)-.5),axis=-1)
        uv[:,i][~use] = np.nan
    return uv
