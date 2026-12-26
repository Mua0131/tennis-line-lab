"""Independent parent sampling with paired physical and timing variants."""
from dataclasses import dataclass
import numpy as np
from ..physics.impact import Ball, Impact
from ..physics.footprint import swept_distance


@dataclass(frozen=True)
class Parents:
    ids: list
    q: np.ndarray
    v: np.ndarray
    tb: np.ndarray
    noise: np.ndarray


def matched(keys,cfg):
    m = cfg['controls']['p1_match']
    ranges = np.array([m['uniform_contact_x_m'],m['uniform_y_m'],*m['velocity_ranges_mps'],m['forecast_ms']])
    samples = np.stack([k.rng(cfg,'trajectory').uniform(*ranges.T) for k in keys])
    # Tick zero is the final nominal A trigger. Identical nominal trigger times
    # share draws across fps. A draw follows its trigger when B exposure moves.
    hz = cfg['study']['noise_tick_hz']
    max_age = max(-m['time_A_ms'][0]*.001, (m['supplementary']['fixed_frames']-1)/min(m['fps']))
    ticks = 1+int(np.ceil(max_age*hz))
    eps = np.stack([k.rng(cfg,'detector').normal(size=(2,ticks,2)) for k in keys])
    return Parents([k.ids(cfg)['parent_id'] for k in keys],samples[:,:2],samples[:,2:5],samples[:,5]*.001,eps)


def sensor_parent(key, cfg):
    """Sample the synthetic edge-defined mixture, never the P1 timing benchmark."""
    d = cfg['controls']['synthetic_reference']
    rng = key.rng(cfg,'trajectory',1)
    j = int(rng.choice(len(d['bucket_probabilities']),p=d['bucket_probabilities']))
    a,b = d['abs_d_bucket_edges_mm'][j:j+2]
    edge = rng.uniform(a,b)*.001*(-1 if rng.random()<d['p_inside'] else 1)
    speed = rng.uniform(*d['speed_mps_uniform'])
    e = np.deg2rad(rng.uniform(*d['elevation_below_horizontal_deg_uniform']))
    az = np.deg2rad(rng.uniform(*d['azimuth_about_outward_normal_deg_uniform']))
    v = speed*np.array([np.cos(e)*np.cos(az),np.cos(e)*np.sin(az),-np.sin(e)])
    y = rng.uniform(*d['along_y_m_uniform'])
    ball = Ball.from_config(cfg)
    d0,_ = swept_distance(Impact([0., y],v,ball),nodes=cfg['study']['support_nodes'])
    tb = .001*rng.uniform(*d['trigger_to_touch_uniform_ms'])
    return Impact([edge-float(d0),y],v,ball),tb,edge
