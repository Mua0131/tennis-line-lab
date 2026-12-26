"""Strict public observation boundary. No optional opaque metadata in a solver request."""
from dataclasses import dataclass,replace,fields
from pathlib import Path
import numpy as np

NAMES=('session','camera','u','time','width','valid','feature','warm','line')
FEATURES=('dx','dy','blur_px','visibility','confidence')
def finite(a):
    if not np.isfinite(a).all():raise ValueError('Nonfinite observations')


@dataclass(frozen=True,slots=True)
class Public:
    session: np.ndarray
    camera: np.ndarray
    u: np.ndarray
    time: np.ndarray
    width: np.ndarray
    valid: np.ndarray
    feature: np.ndarray
    warm: np.ndarray
    line: np.ndarray

    def __post_init__(self):
        n,m,f=self.time.shape
        if not n or m not in (2,3,4) or f!=25:raise ValueError('unsupported view/record size')
        for a,shape in zip(self.arrays().values(),[(n,),(n,m,21),(n,m,f,2),(n,m,f),(n,m),(n,m,f),(n,m,f,5),(n,m,24),(n,)]):
            if a.shape!=shape or a.dtype.hasobject:raise ValueError('contract shape')
            finite(a)
        if self.valid.dtype!=bool or np.any(self.width<0) or np.any(self.width>.01):raise ValueError('bad sensor state')
        if np.any(self.u[~self.valid]) or np.any(self.feature[~self.valid]):raise ValueError('masked padding')
        if not (np.all(self.camera[:,:,12:14]>0) and np.all(self.feature[...,2:]>=0)):raise ValueError('range')
        if np.any(self.warm[:,0]):raise ValueError('unanchored reference')
        if np.any(np.abs(self.time)>.23):raise ValueError('require times relative to trigger in seconds')

    def arrays(self):
        return {k:getattr(self,k) for k in NAMES}

    def subset(self,idx):
        return Public(**{k:v[idx].copy() for k,v in self.arrays().items()})

    def order(self,order):
        # Arbitrary physical storage order. Re-reference warmup corrections in public time.
        q={k:(v[:,order].copy() if v.ndim>1 else v.copy()) for k,v in self.arrays().items()}
        ref=q['warm'][:,0:1,:].copy()
        q['time']+=ref.mean(-1)[:,:,None]
        q['warm']-=ref
        return Public(**q)

    def past(self):
        mask=self.valid&(self.time<=-.030)
        return replace(self,valid=mask,u=np.where(mask[...,None],self.u,0.),
                       feature=np.where(mask[...,None],self.feature,0.))

    def save(self,path):
        np.savez(path,**self.arrays())

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(NAMES):raise ValueError('Private or missing keys in solver request')
            return cls(**{k:z[k] for k in z.files})
