"""Paired bootstrap of one-target-per-parent sessions. Shared weights across every contrast."""
import numpy as np


class Bootstrap:
    def __init__(self,n,repeats,rng):
        if not 1<=n<=65535 or repeats<1:
            raise ValueError('Bad bootstrap dimensions')
        self.n = n
        self.repeats = repeats
        # Rows are parents; a column is one resample of the complete panel.
        self.w = np.empty((n,repeats),dtype=np.uint16)
        for start in range(0,repeats,64):
            count = min(64,repeats-start)
            draws = rng.integers(n,size=(count,n))
            batch = np.bincount((draws+n*np.arange(count)[:,None]).ravel(),minlength=count*n)
            self.w[:,start:start+count] = batch.reshape(count,n).T
        if self.w.max()<256:
            self.w = self.w.astype(np.uint8)
        self.cols = np.arange(repeats)

    def _subset(self,x):
        x = np.asarray(x,float)
        if x.shape!=(self.n,):
            raise ValueError('Wrong number of sessions')
        valid = np.isfinite(x)
        if not valid.all():
            count = self.n-self.w[~valid].sum(axis=0,dtype=np.int32)
        else:
            count = np.full(self.repeats,self.n,dtype=np.int32)
        return x,np.flatnonzero(valid),count

    def mean(self,x):
        x,ids,n = self._subset(x)
        z = np.where(np.isfinite(x),x,0.)
        vals = np.einsum('ij,i->j',self.w,z,dtype=np.float64)
        return np.divide(vals,n,out=np.full(self.repeats,np.nan),where=n>0)

    def quantile(self,x,q=.5):
        """Exactly equivalent to np.quantile(method='linear') on each resampled valid set.

        Start with a partial cumulative count around the target order statistic.
        Expand if any relevant rank is outside; no truncation or approximation.
        """
        x,ids,n = self._subset(x)
        if not 0<=q<=1:
            raise ValueError('Invalid quantile')
        if not len(ids):
            return np.full(self.repeats,np.nan)
        order = ids[np.argsort(x[ids],kind='stable')]
        if x[order[0]]==x[order[-1]]:
            return np.where(n,x[order[0]],np.nan)
        rank = np.maximum(n-1,0)*q
        k = np.floor(rank).astype(int)
        j = np.ceil(rank).astype(int)
        m = len(ids)
        mid = int(round((m-1)*q))
        span = max(8,int(6*np.sqrt(m*q*(1-q))))
        while True:
            lo,hi = max(0,mid-span),min(m,mid+span+1)
            prev = (self.w[order[:lo]].sum(axis=0,dtype=np.int32) if lo<m-hi
                    else n-self.w[order[lo:]].sum(axis=0,dtype=np.int32))
            cdf = np.cumsum(self.w[order[lo:hi]],axis=0,dtype=np.int32)
            cdf += prev
            if not np.any((n>0)&((prev>k)|(cdf[-1]<=j))):
                break
            span *= 2
        # Binary search both adjacent ranks independently for each column.
        def take(r):
            a = np.zeros_like(k)
            b = np.full_like(k,len(cdf)-1)
            while (a<b).any():
                center = (a+b)//2
                mask = cdf[center,self.cols] <= r
                a,b = np.where(mask,center+1,a),np.where(mask,b,center)
            return x[order[a+lo]]
        left,right = take(k),take(j)
        return np.where(n,left+(rank-k)*(right-left),np.nan)


def bounds(sample,probs=(.025,.975)):
    vals = sample[np.isfinite(sample)]
    if not len(vals):
        return np.nan,np.nan
    return tuple(np.quantile(vals,probs))
