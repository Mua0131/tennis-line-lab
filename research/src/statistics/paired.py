"""Exact stratified cluster bootstrap by multiplicities. Never resample frames."""
import numpy as np
from numba import njit,prange

NA='NA'


@njit(cache=True,parallel=True,nogil=True)
def _stats(W,order,x,q):
    """Returns linear empirical quantile or mean for each valid resample."""
    B=len(W)
    y=np.zeros(B);good=np.zeros(B,np.bool_)
    all_good=len(order)==len(x)
    for b in prange(B):
        n=len(x) if all_good else 0
        if not all_good:
            for j in order:n+=int(W[b,j])
        if not n:continue
        good[b]=True
        if q<0:
            s=0.
            for i in order:s+=x[i]*W[b,i]
            y[b]=s/n
        else:
            k=q*(n-1)
            lo=int(k);hi=lo+1
            offset=k-lo;cum=0;left=0.;right=0.
            for i in order:
                nxt=cum+W[b,i]
                if cum<=lo<nxt:left=x[i]
                if cum<=hi<nxt:
                    right=x[i]
                    break
                cum=nxt
            y[b]=left*(1.-offset)+right*offset
    return y,good


def limits(a,level=.95):
    if not len(a):return NA,NA
    p=.5*(1.-level)
    return tuple(map(float,np.quantile(a,[p,1.-p])))


def wilson(k,n):
    if n<=0:return NA,NA
    p=k/n;z=1.959963984540054
    m=(p+.5*z*z/n)/(1+z*z/n)
    h=z*np.sqrt(p*(1-p)/n+.25*z*z/n**2)/(1+z*z/n)
    return (max(0.,m-h) if k else 0.,min(1.,m+h) if k!=n else 1.)


def rate(k,n,prefix):
    lo,hi=wilson(k,n)
    return {prefix:int(k),prefix+'_rate':k/n if n else NA,
            prefix+'_lo':lo,prefix+'_hi':hi,
            prefix+'_upper_one_sided_95_zero': (1.-.05**(1./n)) if n and k==0 else NA}


class Clusters:
    def __init__(self,labels,seed=80453,B=5000):
        labels=np.asarray(labels)
        n=len(labels)
        self.W=np.zeros((B,n),np.uint8)
        self.n=n
        self.B=B
        rng=np.random.default_rng(seed)
        for level in np.unique(labels):
            index=np.flatnonzero(labels==level)
            m=len(index)
            for i in range(0,B,100):
                size=min(B-i,100)
                batch=rng.integers(m,size=(size,m))
                counts=np.bincount((batch+m*np.arange(size)[:,None]).ravel(),minlength=m*size).reshape(size,m)
                if counts.max()>=256:raise ValueError('multiplicity overflow')
                self.W[i:i+size,index]=counts.astype('uint8')
        assert (self.W.sum(1)==n).all()

    def sample(self,x,mask=None,q=.95):
        v=np.ascontiguousarray(x,dtype=np.float64)
        if v.shape!=(self.n,) or not np.isfinite(v).all():raise ValueError('Invalid resampling units')
        idx=np.arange(self.n) if mask is None else np.flatnonzero(mask)
        if q>=0:idx=idx[np.argsort(v[idx],kind='stable')]
        if not len(idx):return np.zeros(self.B),np.zeros(self.B,bool)
        if v[idx].min()==v[idx].max() and len(idx)==self.n:
            return np.full(self.B,v[idx[0]]),np.ones(self.B,bool)
        return _stats(self.W,np.ascontiguousarray(idx,dtype=np.int64),v,float(q))

    def ci(self,x,mask=None,q=.95,level=.95):
        a,ok=self.sample(x,mask,q)
        return limits(a[ok],level)

    def contrast(self,X,mask,coef,q=.95,level=.95):
        active=np.ones(self.B,bool);v=np.zeros(self.B)
        for x,c in zip(X,coef,strict=True):
            y,ok=self.sample(x,mask,q)
            active &= ok
            v+=c*y
        return (*limits(v[active],level),int(active.sum()))


def distribution(x,prefix):
    x=np.asarray(x,float)
    values=(np.mean(x),np.median(x),np.sqrt(np.mean(x*x)),np.quantile(x,.95),np.max(x)) if len(x) else [NA]*5
    return {prefix+'_'+name:value for name,value in zip(['mean','median','rmse','p95','max'],values)}


def describe_diff(out,key,x,mask,B,q):
    data=x[mask]
    out[key]=float(np.mean(data) if q<0 else np.quantile(data,q)) if len(data) else NA
    out[key+'_lo'],out[key+'_hi']=B.ci(x,mask,q)
