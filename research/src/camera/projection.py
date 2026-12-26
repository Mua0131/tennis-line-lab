"""Brown-Conrady projection. R_cw maps world vectors to OpenCV camera coordinates."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.spatial.transform import Rotation

CAL_ORDER = ('rot_x_rad','rot_y_rad','rot_z_rad','Cx_m','Cy_m','Cz_m','fx_px','fy_px','cx_px','cy_px',
             'k1','k2','p1','p2','k3')


def skew(xyz):
    x,y,z = xyz
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def brown(xy, dist):
    x, y = np.moveaxis(np.asarray(xy), -1, 0)
    k1, k2, p1, p2, k3 = dist
    r = x*x+y*y
    a = 1+r*(k1+r*(k2+r*k3))
    return np.stack([x*a+2*p1*x*y+p2*(r+2*x*x), y*a+p1*(r+2*y*y)+2*p2*x*y], axis=-1)


def brown_jac(xy, dist):
    """Single point derivative with respect to pinhole coordinates and (k1,k2,p1,p2,k3)."""
    x,y = xy
    k1,k2,p1,p2,k3 = dist
    r = x*x+y*y
    a = 1+r*(k1+r*(k2+r*k3))
    b = 2*(k1+r*(2*k2+3*r*k3))
    off = x*y*b + 2*p1*x + 2*p2*y
    j = np.array([[a+x*x*b+2*p1*y+6*p2*x, off],
                  [off, a+y*y*b+6*p1*y+2*p2*x]])
    d = np.array([[x*r,x*r*r,2*x*y,r+2*x*x,x*r**3],
                  [y*r,y*r*r,r+2*y*y,2*x*y,y*r**3]])
    return j, d


@dataclass(frozen=True, eq=False)
class Camera:
    name: str
    wh: tuple
    fpp: np.ndarray
    R: np.ndarray
    C: np.ndarray
    dist: np.ndarray

    def __post_init__(self):
        for name, shape in [('fpp',(4,)),('R',(3,3)),('C',(3,)),('dist',(5,))]:
            a = np.array(getattr(self,name), dtype=float, copy=True)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f'Bad {name}')
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if (len(self.wh)!=2 or min(self.wh)<=0 or np.any(self.fpp[:2]<=0)
                or not np.allclose(self.R@self.R.T, np.eye(3), rtol=0, atol=1e-10)
                or abs(np.linalg.det(self.R)-1.)>1.e-10):
            raise ValueError('Invalid sensor geometry')

    @classmethod
    def look_at(cls, name, size, fpp, center, target, dist=(0.,)*5):
        forward = np.asarray(target, float)-center
        norm = np.linalg.norm(forward)
        if norm<1e-12 or np.linalg.norm(forward[:2])<1e-12:
            raise ValueError('Undefined optical axis / roll')
        z = forward/norm
        x = np.cross(z, [0.,0.,1.])
        x /= np.linalg.norm(x)
        return cls(name,tuple(size),fpp,np.stack([x,np.cross(z,x),z]),center,dist)

    @property
    def K(self):
        fx,fy,cx,cy = self.fpp
        return np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])

    @property
    def P(self):
        return self.K @ np.column_stack([self.R,-self.R@self.C])

    def project(self, points):
        p = (np.asarray(points, float)-self.C) @ self.R.T
        z = p[...,2]
        ok = np.all(np.isfinite(p),axis=-1)&(z>1e-10)
        xy = np.divide(p[...,:2], z[...,None], out=np.full_like(p[...,:2],np.nan), where=ok[...,None])
        if np.any(self.dist):
            xy = brown(xy,self.dist)
        uv = xy*self.fpp[:2]+self.fpp[2:]
        visible = ok & np.all((uv>=-.5)&(uv<np.asarray(self.wh)-.5),axis=-1)
        return uv, visible

    def undistort(self, uv, tol=2.e-13):
        """Newton inversion of one point. Output pixels in the original pinhole K."""
        target = (np.asarray(uv,float)-self.fpp[2:])/self.fpp[:2]
        q = target.copy()
        for _ in range(20):
            delta = brown(q,self.dist)-target
            if np.linalg.norm(delta)<tol:
                return q*self.fpp[:2]+self.fpp[2:]
            q -= np.linalg.solve(brown_jac(q,self.dist)[0],delta)
        raise ValueError('Distortion inversion did not converge')

    def perturb(self, delta):
        d = np.asarray(delta,float)
        if d.shape!=(15,):
            raise ValueError('Expected a perturbation in CAL_ORDER')
        return replace(self, R=Rotation.from_rotvec(d[:3]).as_matrix() @ self.R, C=self.C+d[3:6],
                       fpp=self.fpp+d[6:10], dist=self.dist+d[10:])

    def jacobian(self, point, velocity):
        """Derivatives wrt XYZ, exposure midpoint in seconds, then CAL_ORDER (left rotation)."""
        p = self.R@(np.asarray(point)-self.C)
        if p[2]<=1.e-10:
            raise ValueError('Point behind camera')
        q = p[:2]/p[2]
        j, d = brown_jac(q, self.dist)
        f = np.diag(self.fpp[:2])
        jc = f @ j @ np.column_stack([np.eye(2),-q])/p[2]
        jw = jc@self.R
        return np.column_stack([jw,jw@velocity,-jc@skew(p),-jw,np.diag(brown(q,self.dist)),np.eye(2),f@d])

    def crop_resize(self, origin, extent, new_size, covariance=None):
        if (np.any(np.asarray(origin)<0) or np.any(np.asarray(origin)+extent>self.wh) or min(extent)<=0
                or min(new_size)<=0):
            raise ValueError('Invalid crop')
        scale = np.asarray(new_size)/extent
        k = np.r_[self.fpp[:2]*scale, (self.fpp[2:]-origin+.5)*scale-.5]
        cam = replace(self, fpp=k, wh=tuple(new_size))
        if covariance is None:
            return cam
        factors = np.r_[np.ones(6),scale,scale,np.ones(5)]
        return cam, covariance*factors[:,None]*factors[None,:]


def rig(cfg, names=('A','B'), distorted=True):
    g = cfg['controls']['legacy_geometry']
    coeff = cfg['controls']['synthetic_reference']['lens_coefficients'] if distorted else (0.,)*5
    return [Camera.look_at(k,g['resolution_px'],g['intrinsics_px'],g['centers_m'][k],g['aim_m'],coeff)
            for k in names]


def cal_covariance(cam, cfg):
    d = cfg['controls']['synthetic_reference']
    std = np.r_[np.repeat(np.deg2rad(d['rotation_sd_per_axis_deg']),3),
                np.repeat(d['camera_center_sd_per_axis_mm']*.001,3),
                cam.fpp[:2]*d['focal_fraction_sd'],np.repeat(d['principal_point_sd_px'],2),np.zeros(5)]
    return np.diag(std*std)
