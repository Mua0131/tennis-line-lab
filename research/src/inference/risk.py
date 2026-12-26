"""Risk/automatic-rate evaluation. No transfer of an evaluation threshold to deployment."""
import numpy as np
from numba import njit,prange
from .conformal import IN,OUT,policy,ranking,POLICIES
from src.statistics.paired import NA,rate,limits
TARGET_RISK=(.50,.75,.90,.95)


def count(x,a,mask=None):
    v=np.ones(len(a),bool) if mask is None else mask
    n=int(v.sum())
    auto=(a!=0)&v
    k=int(auto.sum())
    tin=x['true_in']
    ni=int(np.sum(tin&auto))
    i2o=int(np.sum((a==OUT)&tin&v))
    o2i=int(np.sum((a==IN)&~tin&v))
    z=rate(i2o+o2i,k,'wrong')
    return dict(n=n,auto=k,manual=n-k,auto_in=int((v&(a==IN)).sum()),auto_out=int((v&(a==OUT)).sum()),
                coverage=k/n if n else NA,review=(n-k)/n if n else NA,manual_per_1000=(n-k)*1000/n if n else NA,
                risk=z['wrong_rate'],auto_true_in=ni,auto_true_out=k-ni,
                **z,**rate(k,n,'decided'),**rate(i2o,ni,'in_out'),**rate(o2i,k-ni,'out_in'),
                wrong_per_all=(i2o+o2i)/n if n else NA,accuracy=1.-z['wrong_rate'] if k else NA)


def operating(x,policy_name,locks,meta,B=None,mask=None):
    actions,w,v=policy(x,policy_name,locks)
    row={**meta,'policy':policy_name,**count(x,actions,mask)}
    if B is not None:
        eligible=actions!=0
        row['risk_lo'],row['risk_hi']=B.ci(x['sign_error'],eligible if mask is None else eligible&mask,q=-1)
        row['coverage_lo'],row['coverage_hi']=B.ci(eligible,mask,q=-1)
    return row


def ranks(x,name,locks):
    ok,conf=ranking(x,name,locks)
    # Any ordering inside a tie is immaterial. Emit only the end of a tied group.
    idx=np.flatnonzero(ok)
    idx=idx[np.argsort(-conf[idx],kind='stable')]
    end=(np.r_[conf[idx][1:]!=conf[idx][:-1],True] if len(idx) else np.empty(0,dtype=bool))
    return idx,end,conf[idx]


def curve(x,name,locks):
    if name=='binary':
        a,_,_=policy(x,name,locks)
        v=a!=0
        k=v.sum()
        if not k:return np.empty((0,6))
        e=x['sign_error'][v]
        return np.array([[k/len(v),e.mean(),e.sum(),k,0.,0.]])
    idx,end,r=ranks(x,name,locks)
    n=len(x['id'])
    reached=np.nonzero(end)[0]+1
    errors=np.cumsum(x['sign_error'][idx])[end]
    coverage=reached/n
    risk=errors/reached
    area=np.cumsum(risk*np.diff(coverage,prepend=0.))
    return np.stack((coverage,risk,errors,reached,r[end],area),axis=1)


@njit(cache=True,parallel=True)
def _reach(weights,idx,end,error,targets):
    """Cluster bootstrap with ties. The target is not exceeded and never extrapolated."""
    B,n=weights.shape
    o=np.zeros((B,len(targets),2))
    area=np.zeros(B)
    for j in prange(B):
        k=0;e=0;prev=0;preve=0;h=0
        for l in range(len(idx)):
            i=idx[l]
            w=int(weights[j,i])
            k+=w
            if error[i]:e+=w
            if not end[l] or k==prev:continue
            area[j]+=(e/k)*(k-prev)/n
            while h<len(targets) and targets[h]*n<k-1.e-9:
                o[j,h,0]=prev;o[j,h,1]=preve
                h+=1
            prev=k;preve=e
        if h<len(targets) and abs(k-targets[h]*n)<1.e-9:
            o[j,h,0]=k;o[j,h,1]=e
    return o,area


def matched(x,name,locks,B,meta,targets=TARGET_RISK):
    """Return descriptive points, area and paired bootstrap variates for chosen rates."""
    n=len(x['id'])
    pts=curve(x,name,locks)
    maximum=float(pts[-1,0]) if len(pts) else 0.
    if name=='binary':
        row=operating(x,name,locks,meta,B)
        row.update(target='only',reachable=bool(len(pts)))
        return [row],{**meta,'policy':name,'maximum':maximum,'area':NA,'normalized':NA,'area_lo':NA,'area_hi':NA},{}
    idx,end,_=ranks(x,name,locks)
    targets=np.array(targets,dtype=float)
    assert np.all(np.diff(targets)>0)
    if B is not None:
        draws,area=_reach(B.W,idx,end,x['sign_error'],targets)
        lo,hi=limits(area)
    else:lo=hi=NA
    rows=[];boot={}
    for j,t in enumerate(targets):
        rank=np.searchsorted(pts[:,0],t+1.e-13,side='right')-1
        can=rank>=0 and maximum+1.e-13>=t
        row={**meta,'policy':name,'target':t,'reachable':bool(can),'maximum':maximum}
        if can:
            k=int(pts[rank,3])
            a=np.zeros(n,np.int8)
            a[idx[:k]]=np.where(x['actual'][idx[:k]]<=1.e-9,IN,OUT)
            row.update(count(x,a))
            row['score_at_tie']=pts[rank,4]
            if B is not None:
                v=draws[:,j,0]>0
                values=draws[:,j,1]/np.maximum(1.,draws[:,j,0])
                row['risk_lo'],row['risk_hi']=limits(values[v])
                row['boot_usable']=int(v.sum())
                boot[float(t)]=values,v
        rows.append(row)
    A=float(pts[-1,5]) if maximum>0. else NA
    return rows,{**meta,'policy':name,'maximum':maximum,'area':A,'normalized':A/maximum if maximum else NA,
                 'area_lo':lo,'area_hi':hi},boot


def common_aurc(curves):
    # Right-step integral over the same domain. Binary has no nontrivial interval.
    c=min([float(v[-1,0]) if len(v) else 0. for k,v in curves.items() if k!='binary'])
    out={}
    for k,z in curves.items():
        if k=='binary' or not c:out[k]=NA;continue
        out[k]=float(np.diff(np.minimum(z[:,0],c),prepend=0.)@z[:,1])
    return c,out
