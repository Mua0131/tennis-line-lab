"""Two marginal split-conformal sets and public-only decision policies."""
from decimal import Decimal,ROUND_CEILING
from statistics import NormalDist
import numpy as np

TARGETS=(90,95)
# Independent targets. Raw = propagated variance, Laplace = Hessian reference.
POSITION=('Gaussian','Laplace','DevFixed','EuclideanCP','MahalanobisCP')
DISTANCE=('RawEdge','LaplaceEdge','DevEdge','AbsoluteCP','EdgeCP')
SCORES={'EuclideanCP':'xy','MahalanobisCP':'md','AbsoluteCP':'edge','EdgeCP':'zd'}
POLICIES=('binary','fixed','sigma','cp')
EPS=1.e-9  # mm
IN=1;OUT=-1;REVIEW=0


def rank(n,coverage):
    if n<0 or not 0<coverage<1:raise ValueError('Require positive probability below one')
    return int((Decimal(n+1)*Decimal(str(coverage))).to_integral_value(rounding=ROUND_CEILING))


def order(values,coverage):
    v=np.asarray(values,np.float64)
    if v.ndim!=1 or np.any(~np.isfinite(v)) or np.any(v<0.):raise ValueError('Invalid scores')
    n=len(v)
    k=rank(n,coverage)
    return dict(n=n,k=k,unbounded=k>n,value=float(np.partition(v,k-1)[k-1]) if k<=n else None)


def gaussian(t,position):
    return np.sqrt(-2.*np.log1p(-t/100.)) if position else NormalDist().inv_cdf(.5+.005*t)


def develop(d):
    v=d['eligible']
    if not v.any():raise ValueError('no valid development sample')
    return dict(n=int(v.sum()),fixed_band=float(np.quantile(np.abs(d['actual'][v]),.25)),
                xy_scale=float(np.sqrt(np.mean(d['xy'][v]**2)/2.)),
                d_scale=float(np.sqrt(np.mean(d['edge'][v]**2))))


def calibrate(x):
    v=x['eligible']
    return {str(t):{name:order(x[key][v],t/100.) for name,key in SCORES.items()} for t in TARGETS}


def quad(x,C):
    if len(x)==0:return np.empty(0)
    if not np.allclose(C,C.swapaxes(1,2),rtol=1.e-10,atol=1.e-10):raise ValueError('not symmetric')
    # Positive definiteness is checked before any use; no eigenvalue clipping.
    R=np.linalg.cholesky(C)
    v=np.linalg.solve(R,x[:,:,None])
    return np.linalg.norm(v[:,:,0],axis=1)


def augmented_scores(score,cov):
    """Evaluation only, after a prediction has been sealed."""
    v=score['ok']&cov['usable']
    out=dict(score,eligible=v)
    x=np.stack((score['x'],score['y']),axis=1)
    for key,pref in [('all',''),('laplace','lp_')]:
        s=cov[key][v]
        if np.any(s[:,2,2]<=0.):raise ValueError('nonpositive edge uncertainty')
        c=s[:,:2,:2]
        md=quad(x[v],c)
        eig,vec=np.linalg.eigh(c)
        sd=np.sqrt(s[:,2,2])
        for k,y in [('md',md),('zd',score['edge'][v]/sd),('sigma',sd),
                    ('area_unit',np.pi*np.sqrt(np.linalg.det(c))),
                    ('minor',np.sqrt(eig[:,0])),('major',np.sqrt(eig[:,1])),
                    ('angle_deg',np.rad2deg(np.arctan2(vec[:,1,1],vec[:,0,1]))%180.)]:
            a=np.zeros(len(v))
            a[v]=y
            out[pref+k]=a
    for r in out.values():
        if not np.isfinite(r).all():raise ValueError('nonfinite score')
    return out


def rad(name,t,dev,cal):
    if name in SCORES:return cal[str(t)][name]['value']
    if name in POSITION:
        return gaussian(t,True)*(dev['xy_scale'] if name=='DevFixed' else 1.)
    if name not in DISTANCE:raise KeyError(name)
    return gaussian(t,False)*(dev['d_scale'] if name=='DevEdge' else 1.)


def radius_vec(x,name,t,locks):
    r=np.zeros(len(x['root']))
    bounded=x['eligible'].copy()
    for seed in np.unique(x['root']):
        m=x['root']==seed
        d=locks[str(seed)]
        q=rad(name,t,d['dev'],d['cal'])
        if q is None:bounded[m]=False
        else:r[m]=q
    return r,bounded


def interval(x,name,t,locks):
    r,b=radius_vec(x,name,t,locks)
    unit=np.ones(len(r))
    if name in ('Gaussian','MahalanobisCP','Laplace'):
        pre='lp_' if name=='Laplace' else ''
        score=x[pre+'md'];size=x[pre+'area_unit']*r*r
    elif name in POSITION:
        score=x['xy'];size=np.pi*r*r
    elif name in ('EdgeCP','RawEdge','LaplaceEdge'):
        pre='lp_' if name=='LaplaceEdge' else ''
        score=x[pre+'zd'];unit=x[pre+'sigma'];size=2*r*unit
    elif name in DISTANCE:
        score=x['edge'];size=2*r
    else:raise KeyError(name)
    size[~b]=0.
    return b,(score<=r)|~b,size


def decision(actual,half,eligible):
    """Interval entirely in x<=0 means IN; open lower bound for OUT. No truth inputs."""
    if np.any(half<0.) or not np.isfinite(actual).all() or not np.isfinite(half).all():
        raise ValueError('invalid decision interval')
    a=np.zeros(len(actual),np.int8)
    a[eligible&(actual+half<=EPS)]=IN
    a[eligible&(actual-half>EPS)]=OUT
    return a


def policy(x,name,locks):
    ok=x['eligible'].copy()
    act=x['actual']
    half=np.zeros_like(act)
    if name=='fixed':
        for seed in np.unique(x['root']):half[x['root']==seed]=locks[str(seed)]['dev']['fixed_band']
    elif name=='sigma':half=1.96*x['sigma']
    elif name=='cp':
        r,ok=radius_vec(x,'EdgeCP',95,locks)
        half=x['sigma']*r
    elif name!='binary':raise KeyError(name)
    return decision(act,half,ok),half,ok


def ranking(x,name,locks):
    """Confidence for curves at multiples of the deployment threshold, keeping score ties."""
    if name=='binary':raise ValueError('A single decision point has no ranking')
    _,half,ok=policy(x,name,locks)
    # Exact zero-width cases (zero quantile) form a common highest-priority block.
    r=np.zeros(len(ok))
    v=ok&(half>0.)
    r[v]=np.abs(x['actual'][v])/half[v]
    r[ok&~v]=np.max(r,initial=0.)+1.
    return ok,r
