"""Geometry and calls. Scores are downstream of prediction sealing."""
import numpy as np
from .paired import NA,distribution,rate,describe_diff
from src.joint.engine import ERROR

MISSES=['ok','insufficient_incoming','outgoing_or_turn','no_bracket','invalid_support_or_state','ill_conditioned','excess_rms','invalid_branch','unfinished']
BINS=['all','[0,5)','[5,20)','[20,50]','(50,100]','(100,inf)','tangent']


def buckets(d):
    x=np.abs(d)
    return [np.ones(len(d),bool),x<5,(x>=5)&(x<20),(x>=20)&(x<=50),
            (x>50)&(x<=100),x>100,x<=1.e-9]


def calculate(p,h,a,seed):
    if not np.array_equal(p.session,a.session):raise ValueError('pair mismatch')
    n=len(p.session)
    g=h.g
    ref=g[:,15]*1.e3
    q=a.z[:,:2]-g[:,:2]
    err=(a.d-g[:,15,None])*1.e3
    dc=1.e3*(p.time+a.dt[:,:,None]-h.t)
    cmean=np.mean(dc,axis=-1)
    residuals=a.diagnostics
    active=residuals[...,6]>0
    gap=p.valid.sum(2)
    w=np.arange(25)
    longest=np.zeros(len(g))
    consecutive=np.zeros(p.valid.shape[:2])
    for j in w:
        consecutive=(consecutive+1)*(~p.valid[:,:,j])
        longest=np.maximum(longest,consecutive.max(1))
    C=h.camera[:,:,9:12]-np.column_stack((g[:,:2],np.full(n,.0335)))[:,None,:]
    C/=np.linalg.norm(C,axis=-1,keepdims=True)
    angle=np.rad2deg(np.arccos(np.clip(np.sum(C[:,0]*C[:,1],axis=1),-1.,1.)))
    def avg(values,mask):return np.sum(values*mask,axis=(1,2))/np.maximum(1,mask.sum((1,2)))
    cond=a.stats[:,10]
    return dict(id=p.session,root=np.full(n,seed),code=a.code,ok=a.ok,truth=ref,actual=a.d[:,0]*1000,
                incoming_speed=g[:,19],angle=angle,visibility=p.valid.mean((1,2)),gap_frames=longest,
                cameras=(gap>0).sum(1),measurements=p.valid.sum((1,2)),
                blur=avg(p.feature[...,2],p.valid),x=1000*q[:,0],y=1000*q[:,1],
                dx=1000*a.z[:,0],dy=1000*a.z[:,1],event_ms=a.z[:,2]*1000,
                xy=1000*np.linalg.norm(q,axis=1),normal=1000*np.abs(q[:,0]),edge=np.abs(err[:,0]),
                signed=err[:,0],native=np.abs(err[:,1]),side=a.d[:,1]*1000,
                time=np.abs((a.z[:,2]-g[:,2])*1000),time_signed=(a.z[:,2]-g[:,2])*1000,
                vin=np.linalg.norm(a.z[:,3:6]-g[:,3:6],axis=-1),
                vout=np.linalg.norm(a.z[:,6:9]-g[:,6:9],axis=-1),
                clock=np.abs(cmean[:,1]),clock_signed=cmean[:,1],all_clock_rms=np.sqrt(np.mean(dc[:,1:]**2,axis=(1,2))),
                reprojection=a.stats[:,1],normalized=avg(residuals[...,4],active),
                downweight=avg((residuals[...,5]<1.).astype(float),active),pivots=cond,
                iterations=a.stats[:,7],termination=a.stats[:,9].astype(np.int8),profile_gap=a.stats[:,12],
                fit_gap_mm=a.stats[:,14],fit_gap_ms=a.stats[:,15],
                sign_error=(a.d[:,0]<=1.e-12)!=(g[:,15]<=1.e-12),true_in=g[:,15]<=1.e-12)


def pooled(data):
    return {k:np.concatenate([v[k] for v in data]) for k in data[0]}


def calls(x,extra,ok=None):
    valid=x['ok'] if ok is None else ok
    rows=[]
    for name,b in zip(BINS,buckets(x['truth'])):
        m=b&valid
        n,v=int(b.sum()),int(m.sum())
        for target,key in [('common','actual'),('native','side')]:
            if target=='native' and 'past' in str(extra.get('task','')):continue
            correct=x['true_in']==(x[key]<=1.e-9)
            k=int((~correct&m).sum())
            rows.append({**extra,'decoder':target,'bin':name,'n':n,'valid':v,'failed':n-v,
                         'ref_in':int((b&x['true_in']).sum()),'ref_out':int((b&~x['true_in']).sum()),
                         'in_out':int((m&x['true_in']&~correct).sum()),'out_in':int((m&~x['true_in']&~correct).sum()),
                         'correct':v-k,'accuracy':(v-k)/v if v else NA,**rate(k,v,'wrong')})
    return rows


def summary(x,base,mask=None,B=None):
    m=x['ok'] if mask is None else mask
    n=len(m);v=int(m.sum())
    a={**base,'n':n,'valid':v,'valid_rate':v/n,'invalid':n-v,'converged':int((m&(x['termination']==0)).sum()),
       'cap_stops':int((m&(x['termination']==1)).sum()),'stalled':int((m&(x['termination']==2)).sum())}
    for k in ['xy','normal','edge','time','vin','clock','native','vout','reprojection','all_clock_rms']:
        if k in ['native','vout'] and 'past' in str(base.get('task','')):continue
        a.update(distribution(x[k][m],k))
    for k in ['x','y','signed','time_signed','clock_signed','normalized','downweight','iterations',
              'pivots','profile_gap','fit_gap_mm','fit_gap_ms']:
        a[k+'_avg']=np.mean(x[k][m]) if v else NA
    for k in ['visibility','cameras','gap_frames','angle','blur','measurements']:
        a[k+'_avg']=np.mean(x[k])
    a.update(rate(int((x['sign_error']&m).sum()),v,'wrong'))
    if B is not None:
        for label,q in [('edge',.95),('xy',.95),('normal',-1)]:
            key=label+('_p95' if q>.5 else '_mean')
            a[key+'_lo'],a[key+'_hi']=B.ci(x[label],m,q)
    return a


def compare(a,b,B,meta,expanded=True):
    """All signs are treatment minus reference. Validity masks also enter each resample."""
    if not np.array_equal(a['id'],b['id']):raise ValueError('unpaired panels')
    v=a['ok']&b['ok']
    n=len(v);nm=int(v.sum())
    row={**meta,'n':n,'both_valid':nm,'treatment_valid':int(a['ok'].sum()),'reference_valid':int(b['ok'].sum()),
         'new_fail':int((b['ok']&~a['ok']).sum()),'rescued':int((a['ok']&~b['ok']).sum())}
    for k in (['edge','xy','normal','time'] if expanded else ['edge']):
        u,w=a[k],b[k]
        key=k+'_p95_diff'
        row[key]=np.quantile(u[v],.95)-np.quantile(w[v],.95) if nm else NA
        row[key+'_lo'],row[key+'_hi'],row['boot_usable']=B.contrast([u,w],v,[1,-1])
        row[k+'_treat_p95']=np.quantile(u[v],.95) if nm else NA
        row[k+'_ref_p95']=np.quantile(w[v],.95) if nm else NA
        describe_diff(row,k+'_mean_diff',u-w,v,B,-1.)
        if expanded or k=='edge':describe_diff(row,k+'_paired_median',u-w,v,B,.5)
    describe_diff(row,'error_rate_diff',a['sign_error'].astype(float)-b['sign_error'],v,B,-1.)
    describe_diff(row,'failure_diff',b['ok'].astype(float)-a['ok'],np.ones(n,bool),B,-1.)
    return row


def failure_codes(x,meta):
    k=np.bincount(x['code'],minlength=len(ERROR))
    return {**meta,**{label:int(k[num]) for num,label in ERROR.items()}}
