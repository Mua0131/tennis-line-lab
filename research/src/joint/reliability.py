"""Low-dimensional pixel bias / conditional variance learned only from labelled fit rallies."""
from dataclasses import dataclass
import numpy as np


def design(f):
    # The first basis functions for signed bias vanish at point exposure.
    x,y,l,v,c=f.T
    t=l/3.
    a=1.-v
    return (np.stack((t,t*t,t*x,t*y,t*a,t*(1.-c)),axis=1),
            np.stack((np.ones_like(t),t*t,t,a,t*t*a,1.-c),axis=1))


def examples(f,pix,mu,valid):
    n=valid.sum(axis=(1,2))
    event=np.nonzero(valid)[0]
    q=f[valid]
    er=pix[valid]-mu[valid]
    local=np.column_stack((er[:,0]*q[:,0]+er[:,1]*q[:,1],er[:,1]*q[:,0]-er[:,0]*q[:,1]))
    X,Y=design(q)
    return X,Y,local,1./n[event]


def ridge(X,Y,w,k):
    M=X.T*w
    return np.linalg.solve(M@X+k*w.sum()*np.eye(X.shape[1]),M@Y)


@dataclass(frozen=True)
class Reliability:
    mean:np.ndarray
    variance:np.ndarray
    ridge:float
    active:bool=True

    @classmethod
    def fit(cls,sets,k):
        parts=[examples(a.feature,a.u,b.uv,a.valid) for a,b in sets]
        X,Y,e,w=(np.concatenate(a,axis=0) for a in zip(*parts))
        beta=ridge(X,e,w,k)
        V=ridge(Y,(e-X@beta)**2,w,k)
        return cls(beta,V,float(k))

    @classmethod
    def constant(cls):
        return cls(np.zeros((6,2)),np.array([[.25,.25]]+[[0.,0.]]*5),0.,False)

    def predict(self,f):
        X,Y=design(f)
        b=np.clip(X@self.mean,-1.,1.)
        var=np.clip(Y@self.variance,.04,36.)
        return b,var

    def dev_loss(self,p,h):
        f=p.feature[p.valid]
        b,d=self.predict(f)
        _,_,e,w=examples(p.feature,p.u,h.uv,p.valid)
        return float(np.average(np.sum(np.log(d)+(e-b)**2/d,axis=1),weights=w))

    def as_dict(self):
        return dict(mean=self.mean.tolist(),variance=self.variance.tolist(),ridge=self.ridge,active=self.active)

    @classmethod
    def load(cls,d):return cls(np.array(d['mean']),np.array(d['variance']),float(d['ridge']),bool(d['active']))


def weights(p,model,anisotropic,bias,weighted,oracle=False):
    """Symmetric inverse square-root, with a fixed jitter surrogate in both axes.
    Trace-preserving isotropic ablation. Unmeasured exposure covariance never enters this function.
    """
    valid=p.valid
    out=p.u.copy()
    L=np.zeros((*valid.shape,3))
    if not weighted:
        L[...,0]=2.
        L[...,2]=2.
        return out,L
    u=p.feature[valid]
    if oracle:
        b=np.zeros((len(u),2))
        d=np.repeat((.25/np.maximum(.05,u[:,3]))[:,None],2,axis=1)
        d[:,0]+=.25*u[:,2]**2/12.
    else:b,d=model.predict(u)
    x,y=u[:,0],u[:,1]
    if bias:
        out[valid]-=np.column_stack((x*b[:,0]-y*b[:,1],y*b[:,0]+x*b[:,1]))
    # Frame-level timing jitter is not the same as the session-level clock prior.
    width=np.broadcast_to(p.width[:,:,None],valid.shape)[valid]
    speed=np.minimum(12500.,u[:,2]/np.maximum(.000125,width))
    d[:,0]+=(.00005*speed)**2
    if not anisotropic:d[:]=d.mean(1)[:,None]
    w=1./np.sqrt(d)
    a,h=w[:,0],w[:,1]
    L[valid]=np.column_stack((x*x*a+y*y*h,x*y*(a-h),y*y*a+x*x*h))
    return out,L
