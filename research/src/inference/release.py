"""Label-free release of calibrated regions and deployment decisions."""
import numpy as np
from .conformal import TARGETS,POLICIES,radius_vec,policy


def regions(a,cov,seed,locks):
    ok=a.ok&cov['usable']
    n=len(ok)
    x=dict(eligible=ok,root=np.full(n,seed),actual=1000.*a.d[:,0],sigma=np.zeros(n))
    x['sigma'][ok]=np.sqrt(cov['all'][ok,2,2])
    v,w=np.linalg.eigh(cov['all'][ok,:2,:2])
    pos=np.zeros((n,2));pos[ok]=np.sqrt(v[:,::-1])
    degrees=np.zeros(n)
    degrees[ok]=np.rad2deg(np.arctan2(w[:,1,1],w[:,0,1]))%180.
    out=dict(id=a.session,eligible=ok,center_mm=a.z[:,:2]*1000.,angle_deg=degrees,edge_mm=x['actual'],edge_sd_mm=x['sigma'])
    for k in POLICIES:
        act,half,bounded=policy(x,k,locks)
        out['call_'+k]=act
    for t in TARGETS:
        q,b=radius_vec(x,'MahalanobisCP',t,locks)
        out['finite_xy_'+str(t)]=b
        out['axes_mm_'+str(t)]=pos*q[:,None]
        q,b=radius_vec(x,'EdgeCP',t,locks)
        out['finite_d_'+str(t)]=b
        out['range_mm_'+str(t)]=x['actual'][:,None]+np.array([-1.,1.])[None,:]*(q*x['sigma'])[:,None]
    # For a failed / unbounded slot the numeric padding is ignored. Always check its flag.
    return out
