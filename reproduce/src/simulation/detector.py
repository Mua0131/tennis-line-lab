"""Stochastic centroid detector. Exact visibility and injected noise stay private."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Detector:
    floor_px: float = .5
    blur_variance_scale: float = .25
    bias_fraction: float = 0.
    miss_probability: float = .05
    angle_sd: float = .08
    length_sd: float = .2
    visibility_sd: float = .06

    def __post_init__(self):
        if (min(self.floor_px,self.blur_variance_scale,self.angle_sd,self.length_sd,self.visibility_sd)<0 or
                not 0<=self.miss_probability<=1 or not np.isfinite(list(self.__dict__.values())).all()):
            raise ValueError('Bad detector parameters')

    @classmethod
    def from_config(cls, cfg):
        d,s = cfg['controls']['synthetic_reference'],cfg['study']
        return cls(d['per_coordinate_floor_sd_px'],d['detector_line_variance_multiplier'],
                   d['signed_bias_as_blur_fraction'],d['random_dropout_probability'],
                   s['feature_angle_sd_rad'],s['feature_length_sd_px'],s['feature_visibility_sd'])

    def noise(self, exposure):
        if exposure.status!='visible':
            raise ValueError('No centroid')
        u = exposure.direction
        basis = np.array([u,[-u[1],u[0]]]).T
        var = self.floor_px**2/max(.05,exposure.visibility)
        std = np.sqrt([var+self.blur_variance_scale*exposure.length**2/12, var])
        return self.bias_fraction*exposure.length*u, basis*std

    def observe(self, exposure, normal_draws, drop_draw, wh):
        # Draws are keyed by frame before any decisions. A missing frame cannot shift later noise.
        empty = dict(u_px=None, v_px=None, cov_uu=None, cov_uv=None, cov_vv=None, blur_dx=None, blur_dy=None,
                     blur_px=None, visibility_proxy=None, confidence=None, heatmap_kurtosis=None,
                     heatmap_variance_px2=None, reliability_source='none')
        z = np.asarray(normal_draws)
        if z.shape!=(5,) or not np.isfinite(z).all() or not 0<=drop_draw<=1:
            raise ValueError('Invalid noise draw')
        if exposure.status!='visible':
            return dict(**empty, valid=False, reason=exposure.status), {}
        bias, factor = self.noise(exposure)
        uv = exposure.centroid+bias+factor@z[:2]
        diagnostic = dict(noise_cov=(factor@factor.T).tolist(), bias_px=bias.tolist(),
                          latent_uv=exposure.centroid.tolist(), visibility=exposure.visibility,
                          latent_blur_px=exposure.length)
        if drop_draw<self.miss_probability or (self.miss_probability==1):
            return dict(**empty,valid=False,reason='missed'), diagnostic
        if np.any(uv<-.5) or np.any(uv>=np.asarray(wh)-.5):
            return dict(**empty,valid=False,reason='clipped_detection'), diagnostic
        # A noisy public feature proxy. The covariance heuristic is independent of injection parameters.
        angle = np.arctan2(*exposure.direction[::-1])+self.angle_sd*z[2]
        u = np.array([np.cos(angle),np.sin(angle)])
        length = max(0.,float(exposure.length+self.length_sd*z[3]))
        visibility = float(np.clip(exposure.visibility+self.visibility_sd*z[4],.01,1.))
        if exposure.length<1.e-8:
            length = 0.
            u = np.array([1.,0.])
        cov = (.6**2/max(.1,visibility))*np.eye(2)+np.outer(u,u)*(.10*length**2/12)
        return dict(valid=True,reason=None,u_px=float(uv[0]),v_px=float(uv[1]),cov_uu=float(cov[0,0]),
                    cov_uv=float(cov[0,1]),cov_vv=float(cov[1,1]),blur_dx=float(u[0]),blur_dy=float(u[1]),
                    blur_px=length,visibility_proxy=visibility,confidence=visibility/(1+length/10),
                    heatmap_kurtosis=None,heatmap_variance_px2=None,reliability_source='noisy_proxy_v1'),diagnostic
