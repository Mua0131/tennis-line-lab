"""Trajectory-level metrics. Distances in mm, time in ms, speed in m/s."""
import numpy as np
from scipy.stats import norm

STATS = ('mean','median','rmse','p95','max')
BINS = ('[0,5)','[5,20)','[20,50]','(50,100]','(100,inf)')


def bucket(d_mm):
    a = np.abs(np.asarray(d_mm))
    if not np.isfinite(a).all():
        raise ValueError('Missing bin reference')
    return np.select([a<5,a<20,a<=50,a<=100],[0,1,2,3],default=4)


def stats(values):
    x = np.asarray(values,float)
    x = x[np.isfinite(x)]
    if not x.size:
        return dict.fromkeys(STATS,np.nan)
    p50,p95 = np.quantile(x,[.5,.95])
    return dict(mean=x.mean(), median=p50, rmse=np.sqrt(np.mean(x*x)), p95=p95, max=x.max())


def wilson(wrong,n):
    if not n:
        return np.nan,np.nan
    z = norm.ppf(.975)
    p = wrong/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    d = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,mid-d),min(1.,mid+d)


def counts(d,dh,zero_mm=1.e-9):
    ref, pred = np.asarray(d,float),np.asarray(dh,float)
    valid = np.isfinite(pred)
    if not np.isfinite(ref).all():
        raise ValueError('Unknown reference')
    actual,estimated = ref<=zero_mm,pred<=zero_mm
    n,k = len(d),int(valid.sum())
    io = int(np.sum(valid & actual & ~estimated))
    oi = int(np.sum(valid & ~actual & estimated))
    lo,hi = wilson(io+oi,k)
    return dict(n=n,valid=k,failed=n-k,ref_in=int(actual.sum()),ref_out=int((~actual).sum()),
                exact_line=int((abs(ref)<=zero_mm).sum()),in_to_out=io,out_to_in=oi,
                correct=k-io-oi,wrong=io+oi,accuracy_pct=100*(k-io-oi)/k if k else np.nan,
                error_pct=100*(io+oi)/k if k else np.nan,wilson_low_pct=100*lo,wilson_high_pct=100*hi,
                invalid_pct=100*(n-k)/n if n else np.nan)
