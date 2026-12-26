"""Coverage at the independent session level, conditional and with calibration refitted."""
import numpy as np
from numba import njit,prange
from src.statistics.paired import Clusters,NA,distribution,rate,limits
from .conformal import interval,POSITION,DISTANCE,SCORES,TARGETS,EPS


def slices(x):
    yield 'all','all',np.ones(len(x['root']),bool)
    for key,f,grid in [('distance_mm',np.abs(x['truth']),[5,20,50,100]),
                       ('speed_mps',x['incoming_speed'],[20,25,30,35]),
                       ('rays_deg',x['angle'],[5,15,55,80]),
                       ('visibility',x['visibility'],[.60,.80,.90,.95])]:
        b=np.digitize(f,grid)
        labels=['below_'+str(grid[0])]+[f'{i}_to_{j}' for i,j in zip(grid[:-1],grid[1:])]+['from_'+str(grid[-1])]
        for i,lab in enumerate(labels):yield key,lab,b==i


def table(x,locks,name,t,meta,B=None,subgroups=False):
    finite,inside,size=interval(x,name,t,locks)
    v=x['eligible']
    rows=[]
    panels=list(slices(x)) if subgroups else [('all','all',np.ones(len(v),bool))]
    for group,level,mask in panels:
        good=v&mask;f=mask&finite
        n=int(mask.sum());m=int(good.sum());k=int(f.sum())
        hit=int((inside&good).sum())
        header={**meta,'method':name,'nominal':t,'group':group,'level':level,
               'space':'position' if name in POSITION else 'edge','unit':'mm2' if name in POSITION else 'mm'}
        row=dict(**header,n=n,eligible=m,bounded=k,nosolve=int((mask&~x['ok']).sum()),
                 no_cov=int((mask&x['ok']&~v).sum()),fallback=n-k,unbounded_valid=m-k,
                 bounded_rate=k/n if n else NA,fallback_rate=1.-k/n if n else NA,
                 miss=m-hit,coverage=hit/m if m else NA,delta=hit/m-t/100. if m else NA,
                 **rate(hit,m,'hit'),**rate(int((f&inside).sum()),k,'finite_hit'),
                 **rate(int((inside&mask).sum()),n,'all_hit'),**distribution(size[f],'size'))
        if B is not None and group=='all':
            row['conditional_lo'],row['conditional_hi']=B.ci(inside,good,q=-1.)
            row['size_mean_lo'],row['size_mean_hi']=B.ci(size,f,q=-1.)
        rows.append(row)
    return rows


@njit(cache=True,parallel=True)
def weighted_order(W,score,idx,t):
    """Re-draw all attempted calibration sessions; eligible count may change."""
    B=len(W)
    r=np.zeros(B);bound=np.zeros(B,np.bool_)
    for j in prange(B):
        n=0
        for i in idx:n+=int(W[j,i])
        k=((n+1)*t+99)//100
        if k>n:continue
        c=0
        for i in idx:
            c+=int(W[j,i])
            if c>=k:
                r[j]=score[i];bound[j]=True
                break
    return r,bound


def refits(calibration,B,methods=tuple(SCORES),targets=TARGETS):
    roots=np.unique(calibration['root'])
    assert len(B.W[0])==len(calibration['id'])
    out={}
    for name in methods:
        key=SCORES[name]
        for t in targets:
            r=np.zeros((B.B,len(roots)))
            b=np.zeros(r.shape,bool)
            for j,root in enumerate(roots):
                chosen=np.flatnonzero((calibration['root']==root)&calibration['eligible'])
                a=chosen[np.argsort(calibration[key][chosen],kind='stable')]
                r[:,j],b[:,j]=weighted_order(B.W,calibration[key],a,t)
            out[name,t]=(roots,r,b)
    return out


@njit(cache=True,parallel=True)
def _pipeline(W,idx,eligible,score,unit,act,miss,qr,qb,position):
    output=np.zeros((len(W),6))
    for j in prange(len(W)):
        n=0;hit=0;b=0;size=0.;auto=0;err=0
        for i in range(len(idx)):
            w=int(W[j,i])
            if w==0 or not eligible[i]:continue
            n+=w
            if not qb[j,idx[i]]:
                hit+=w;continue
            b+=w
            q=qr[j,idx[i]]
            if score[i]<=q:hit+=w
            if position:size+=w*unit[i]*q*q
            else:
                d=q*unit[i]
                size+=w*2.*d
                if act[i]+d<=EPS or act[i]-d>EPS:
                    auto+=w
                    if miss[i]:err+=w
        output[j,0]=n;output[j,1]=hit;output[j,2]=b;output[j,3]=size
        output[j,4]=auto;output[j,5]=err
    return output


def full_pipeline(x,refs,name,t,B):
    roots,q,b=refs[name,t]
    if not np.array_equal(roots,np.unique(x['root'])):raise ValueError('root mismatch')
    unit=(x['area_unit'] if name=='MahalanobisCP' else np.full(len(x['root']),np.pi)
          if name=='EuclideanCP' else x['sigma'] if name=='EdgeCP' else np.ones(len(x['root'])))
    Y=_pipeline(B.W,np.searchsorted(roots,x['root']),x['eligible'],x[SCORES[name]],unit,x['actual'],
                x['sign_error'],q,b,name in POSITION)
    out={}
    for k,m,j in [('coverage',1,0),('size',3,2),('risk',5,4),('auto',4,None)]:
        if name in POSITION and j in (4,None):continue
        den=Y[:,j] if j is not None else np.full(len(Y),len(x['id']))
        v=den>0
        out['pipeline_'+k+'_lo'],out['pipeline_'+k+'_hi']=limits(Y[v,m]/den[v])
        out['pipeline_'+k+'_B']=int(v.sum())
    return out
