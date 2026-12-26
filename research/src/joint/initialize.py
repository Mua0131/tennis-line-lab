"""B1 classic and curvature-corrected, plus common data-only proposals.

All gates use the same public candidate window. 'side' is not a truth label.
The safe outer arcs bound the trigger uncertainty before the first proposal.
"""
import numpy as np
import math
from numba import njit,prange
from .camera import rays,pin
from .dynamics import jit,K,R,T,build_arc,val,vel,root,impulse


@jit
def chol(a):
    n=a.shape[0]
    for i in range(n):
        for k in range(i+1):
            v=a[i,k]
            for j in range(k):v-=a[i,j]*a[k,j]
            if i==k:
                if v<1.e-13 or not math.isfinite(v):return False
                a[i,k]=math.sqrt(v)
            else:a[i,k]=v/a[k,k]
    return True


@jit
def solve(L,b):
    n=L.shape[0]
    for i in range(n):
        for j in range(i):b[i]-=L[i,j]*b[j]
        b[i]/=L[i,i]
    for i in range(n-1,-1,-1):
        for j in range(i+1,n):b[i]-=L[j,i]*b[j]
        b[i]/=L[i,i]


@jit
def bearing(cam,pix,mask):
    n,f=mask.shape
    line=np.zeros((n,f,2,4))
    for i in range(n):
        c=cam[i]
        for k in range(f):
            if not mask[i,k]:continue
            x,y=rays(c,pix[i,k,0],pix[i,k,1])
            for j in range(2):
                q=x if j==0 else y
                for h in range(3):
                    b=c[3*j+h]-q*c[6+h]
                    line[i,k,j,h]=b
                    line[i,k,j,3]+=b*c[9+h]
    return line


@jit
def arc_fit(line,mask,times,limit,side,cd,stereo,iterations):
    """Iteratively remove arc curvature. B1 uses 3D per-frame triangulation followed by OLS.
    The shared initialization instead fits all available rays directly, even with partial missing data.
    """
    m,f=mask.shape
    ref=.060*side
    a=np.zeros((3,K+1))
    v=np.zeros(6)
    w=np.empty(6)
    point=np.empty(3)
    a[2,0]=R
    h=np.empty(3)
    A=np.empty((3,3))
    gram=np.empty((6,6))
    q=np.empty(6)
    st=np.empty(6)
    for j in range(iterations):
        gram.fill(0.)
        q.fill(0.)
        count=0
        for k in range(f):
            if stereo:
                A.fill(0.);point.fill(0.)
            views=0
            tbar=0.
            for i in range(m):
                if mask[i,k] and (times[i,k]-limit)*side>=0:
                    views+=1
                    tbar+=times[i,k]
            if views==0 or (stereo and views<2):continue
            tbar/=views
            for i in range(m):
                if not mask[i,k] or (times[i,k]-limit)*side<0:continue
                dt=times[i,k]-ref
                tr=(tbar-ref) if stereo else dt
                for d in range(3):
                    h[d]=val(a[d],dt)-a[d,0]-a[d,1]*tr
                for l in range(2):
                    r=line[i,k,l]
                    b=r[3]-r[0]*h[0]-r[1]*h[1]-r[2]*h[2]
                    if stereo:
                        for d in range(3):
                            point[d]+=b*r[d]
                            for e in range(d+1):A[d,e]+=r[d]*r[e]
                    else:
                        for d in range(3):w[d],w[d+3]=r[d],r[d]*tr
                        for d in range(6):
                            q[d]+=w[d]*b
                            for e in range(d+1):gram[d,e]+=w[d]*w[e]
                if not stereo:count+=1
            if stereo:
                if not chol(A):continue
                solve(A,point)
                dt=tbar-ref
                for d in range(3):
                    gram[d,d]+=1
                    gram[d+3,d]+=dt
                    gram[d+3,d+3]+=dt*dt
                    q[d]+=point[d];q[d+3]+=point[d]*dt
                count+=1
        if count<(3 if stereo else 5) or not chol(gram):return v,False
        solve(gram,q)
        delta=0.
        for d in range(6):
            delta=max(abs(q[d]-v[d]),delta)
            if abs(q[d])>100 or not math.isfinite(q[d]):return v,False
            v[d]=q[d]
        build_arc(a,v[0],v[1],v[2],v[3],v[4],v[5],cd,0.,0.)
        if delta<1.e-9:break
    dt=root(a,float(side))
    if abs(dt)>.18:return v,False
    for d in range(3):
        st[d]=val(a[d],dt)
        st[d+3]=vel(a[d],dt)
    st[2]=ref+dt
    return st,True


@jit
def proposal(line,mask,times,cd,stereo,past):
    a,ok=arc_fit(line,mask,times,-.028,-1,cd,stereo,10 if stereo else 5)
    x=np.zeros(12)
    if not ok or abs(a[2])>.075 or a[5]>-.15:return x,1
    for j in range(6):x[j]=a[j]
    x[6],x[7],x[8]=impulse(x[3],x[4],x[5],.75,.35)
    x[9]=x[0]+.5*T*(x[3]+x[6])
    x[10]=x[1]+.5*T*(x[4]+x[7])
    x[11]=x[2]+T
    if not past:
        b,ok=arc_fit(line,mask,times,.032,1,cd,stereo,10 if stereo else 5)
        if ok and abs(b[2])<.075 and b[5]>.10 and b[5]<28:
            for j in range(3):x[6+j],x[9+j]=b[3+j],b[j]
        else:return x,2
    return x,0


@jit
def straight(ts,xyz,a,b):
    t=0.;s=0.
    p=np.zeros(6)
    n=b-a
    if n<2:return p,False
    for i in range(a,b):
        t+=ts[i];s+=ts[i]**2
        for d in range(3):
            p[d]+=xyz[i,d]
            p[d+3]+=xyz[i,d]*ts[i]
    u=n*s-t*t
    if u<1.e-10:return p,False
    for d in range(3):
        p[3+d]=(n*p[3+d]-t*p[d])/u
        p[d]=(p[d]-t*p[3+d])/n
    return p,True


@jit
def classic(line,mask,times,past):
    """Standard per-index triangulation, two local straight lines and interpolated contact."""
    m,f=mask.shape
    x=np.zeros(12)
    ts=np.zeros(f);xyz=np.zeros((f,3));n=0
    best=-1
    low=1.e9
    for k in range(f):
        A=np.zeros((3,3));b=np.zeros(3)
        cnt=0;tm=0.
        for i in range(m):
            if not mask[i,k]:continue
            cnt+=1;tm+=times[i,k]
            for l in range(2):
                r=line[i,k,l]
                for j in range(3):
                    b[j]+=r[j]*r[3]
                    for d in range(j+1):A[j,d]+=r[j]*r[d]
        if cnt<2 or not chol(A):continue
        solve(A,b)
        ts[n]=tm/cnt
        for j in range(3):xyz[n,j]=b[j]
        if b[2]<low:best=n;low=b[2]
        n+=1
    if n<3 or (not past and (best<2 or best+2>=n)):return x,1
    end=n if past else best
    left,ok=straight(ts,xyz,max(0,end-3),end)
    if not ok or left[5]>=-.1:return x,2
    for j in range(3):x[3+j]=left[3+j]
    if past:
        x[2]=(R-left[2])/left[5]
        x[0]=left[0]+x[2]*left[3]
        x[1]=left[1]+x[2]*left[4]
        x[6],x[7],x[8]=impulse(x[3],x[4],x[5],.75,.35)
    else:
        right,ok=straight(ts,xyz,best+1,min(best+4,n))
        if not ok or right[5]<.1:return x,2
        x[2]=(right[2]-left[2])/(left[5]-right[5])
        ok=False
        for j in range(3):x[6+j]=right[3+j]
        for k in range(n-1):
            if ts[k]<=x[2]<=ts[k+1] and ts[k+1]>ts[k]:
                u=(x[2]-ts[k])/(ts[k+1]-ts[k])
                for j in range(2):x[j]=(1.-u)*xyz[k,j]+u*xyz[k+1,j]
                ok=True
                break
        if not ok:return x,3
    if abs(x[2])>.075:return x,3
    return x,0


@njit(cache=True,parallel=True)
def propose_batch(cam,pix,mask,times,cd,method,past):
    xx=np.empty((len(cam),12))
    code=np.empty(len(cam),np.int32)
    for i in prange(len(cam)):
        line=bearing(cam[i],pix[i],mask[i])
        if method==0:
            x,err=classic(line,mask[i],times[i],past)
        else:x,err=proposal(line,mask[i],times[i],cd,method==1,past)
        xx[i]=x
        code[i]=err
    return xx,code

@njit(cache=True,parallel=True)
def boundaries(cam,pix,times,width,mask,start,err,cd):
    """Score adjacent candidate partitions using the two independent data-only proposals."""
    cuts=start[:,2].copy()
    for i in prange(len(start)):
        if err[i]!=0:continue
        x=start[i]
        a=np.empty((3,K+1));b=np.empty((3,K+1))
        build_arc(a,x[0],x[1],R,x[3],x[4],x[5],cd,0.,0.)
        build_arc(b,x[9],x[10],R,x[6],x[7],x[8],cd,0.,0.)
        best=1.e60
        for q in range(7):
            cut=max(-.028,min(.028,x[2]+(q-3)/480.))
            total=0.
            m=0
            for c in range(cam.shape[1]):
                for j in range(25):
                    if not mask[i,c,j]:continue
                    t=times[i,c,j]
                    if abs(t-x[2])>.037:continue
                    half=.001+width[i,c]*.5
                    if cut-half<t<cut+T+half:continue
                    w=a if t<cut else b
                    h=(t-x[2]) if t<cut else (t-x[11])
                    u,v,z=pin(cam[i,c],val(w[0],h),val(w[1],h),val(w[2],h))
                    total+=min(160.,(u-pix[i,c,j,0])**2+(v-pix[i,c,j,1])**2)
                    m+=1
            value=total/max(1,m)+.02*(q-3)**2
            if m>=3 and value<best:
                cuts[i]=cut
                best=value
    return cuts
