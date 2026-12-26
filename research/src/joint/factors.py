"""Shooting factors and exposure Jacobians for the shared optimizer.

Modes 0: continuous event. 1: asynchronous factor graph, states eliminated.
2: independent arcs. 3: strict forecast. Local parameter increments are scaled.
Clock and common pose corrections live once per view, never once per frame.
"""
import numpy as np
import math
from .dynamics import (jit, G, K, R, T, CD, SPIN_GAIN, build_arc, val, vel, impulse,
                       shooting, make_chart, coefficients, graph_init)
from .camera import project

DXY=.02
DCLOCK=.0005
QX=np.array([-.7745966692414834,0.,.7745966692414834])
QW=np.array([5./9.,8./9.,5./9.])


@jit
def dimension(mode):
    if mode==1:return 13
    if mode==2:return 12
    if mode==3:return 6
    return 9


@jit
def units(mode):
    m=dimension(mode)
    s=np.full(m,.5)
    s[0]=s[1]=DXY
    s[2]=DXY if mode==1 else .001
    if mode==1:s[9:]=1.
    if mode==2:
        s[9]=s[10]=DXY
        s[11]=.001
    return s


@jit
def curve(x,mode,cd,z,c,b):
    if mode==0 or mode==1:
        if not make_chart(x,mode==1,cd,z,c):return False
        q,r,s=impulse(z[3],z[4],z[5],.75,.35)
        b[0]=(z[6]-q)/.60;b[1]=(z[7]-r)/.60;b[2]=(z[8]-s)/.35
    else:
        if not (-.090<x[2]<.090 and -30.<x[5]<-.12 and abs(x[0])<5. and abs(x[1])<9.):
            return False
        for j in range(6):z[j]=x[j]
        build_arc(c[0],x[0],x[1],R,x[3],x[4],x[5],cd,0.,0.)
        if mode==2:
            if not (-.09<x[11]<.09 and .08<x[8]<30. and abs(x[9])<5. and abs(x[10])<9.):return False
            for j in range(6,9):z[j]=x[j]
            build_arc(c[2],x[9],x[10],R,x[6],x[7],x[8],cd,0.,0.)
        else:
            z[6],z[7],z[8]=impulse(x[3],x[4],x[5],.75,.35)
        b[:]=0.
    for j in range(3,9):
        if abs(z[j])>70.:return False
    return True


@jit
def jet(x,mode,cd,full,z,c,b,jt,jc,jb):
    if not curve(x,mode,cd,z,c,b):return False
    if not full:return True
    # Differentiate polynomial coefficients before evaluating at image times.
    # Moving time origin and shutter terms are subsequently handled analytically.
    scale=units(mode)
    n=len(scale)
    left=np.zeros_like(c);right=np.zeros_like(c)
    bl=np.empty(3);br=np.empty(3)
    zl=np.empty(9);zr=np.empty(9)
    w=x.copy()
    eps=1.e-4
    for k in range(n):
        w[k]=x[k]-scale[k]*eps
        if not curve(w,mode,cd,zl,left,bl):return False
        w[k]=x[k]+scale[k]*eps
        if not curve(w,mode,cd,zr,right,br):return False
        w[k]=x[k]
        jt[k]=(zr[2]-zl[2])/(2.*eps)
        for d in range(3):
            jb[d,k]=(br[d]-bl[d])/(2.*eps)
        for h in range(3):
            for d in range(3):
                for j in range(K+1):
                    jc[k,h,d,j]=(right[h,d,j]-left[h,d,j])/(2.*eps)
    return True


@jit
def observe(cam,eta,mid,width,mode,seg,post_t,z,c,jt,jc,n,full,uv,J):
    """Integrate the derivative under the shutter.
    At each moving boundary the left/right projected positions agree, so boundary
    terms cancel exactly. Independent arcs use only windows assigned to a flight.
    Last 11 columns: exposure midpoint derivative in px/s, and pose increments.
    """
    uv[:]=0.
    if full:J[:]=0.
    lo=mid-.5*width
    hi=mid+.5*width
    pp=np.empty((2,13))
    groups=3 if (mode<2 and width>0.) else 1
    for h in range(groups):
        end=hi if h==groups-1 else min(hi,z[2]+h*T)
        if end<=lo and width>0.:continue
        if mode>=2:idx=seg
        elif groups==1:idx=0 if mid<z[2] else (1 if mid<z[2]+T else 2)
        else:idx=h
        start=z[2] if idx!=2 else (post_t if mode==2 else z[2]+T)
        nq=3 if width>0 else 1
        for q in range(nq):
            dt=(.5*(end+lo)+.5*(end-lo)*QX[q] if width>0 else mid)-start
            wt=.5*QW[q]*(end-lo)/width if width>0 else 1.
            px,py,pz=val(c[idx,0],dt),val(c[idx,1],dt),val(c[idx,2],dt)
            a,b,ok=project(cam,eta,px,py,pz,pp)
            if not ok:return False
            uv[0]+=wt*a;uv[1]+=wt*b
            if not full:continue
            vx,vy,vz=vel(c[idx,0],dt),vel(c[idx,1],dt),vel(c[idx,2],dt)
            p0=pp[0,0]*vx+pp[0,1]*vy+pp[0,2]*vz
            p1=pp[1,0]*vx+pp[1,1]*vy+pp[1,2]*vz
            J[0,n]+=wt*p0;J[1,n]+=wt*p1
            for k in range(n):
                tx=jt[k] if mode!=2 or idx==0 else (.001 if k==11 else 0.)
                a=val(jc[k,idx,0],dt)
                b=val(jc[k,idx,1],dt)
                d=val(jc[k,idx,2],dt)
                J[0,k]+=wt*(pp[0,0]*a+pp[0,1]*b+pp[0,2]*d-p0*tx)
                J[1,k]+=wt*(pp[1,0]*a+pp[1,1]*b+pp[1,2]*d-p1*tx)
            for k in range(10):
                J[0,n+1+k]+=wt*pp[0,3+k]
                J[1,n+1+k]+=wt*pp[1,3+k]
        lo=end
    return True


@jit
def rank1(H,g,J,r,ir):
    for i in range(len(ir)):
        qi=ir[i]
        x=J[i]
        g[qi]+=x*r
        for j in range(i+1):H[qi,ir[j]]+=x*J[j]


@jit
def linear(x,cam,mask,times,width,pix,L,mode,cut,opts,full,record,H,g,diagnostic,info):
    """Evaluate a block-arrowhead normal system, camera-local blocks last.
    opts = clocks, pose, cd, shutter, bounce, huber, cap, rms_limit, pivot_limit.
    Diagnostic layout: predicted UV, residual UV, normalized norm, robust weight,
    active segment+1, midpoint derivative UV, then derivatives w.r.t. local variables.
    """
    m,f=mask.shape
    n=dimension(mode)
    clocks=opts[0]>0
    pose=opts[1]>0
    nc=m-1 if clocks else 0
    body=n+nc
    pl=10 if pose else 0
    hub=opts[5]
    z=np.empty(9);c=np.zeros((3,3,K+1));b=np.empty(3)
    jt=np.empty(n);jc=np.empty((n,3,3,K+1));jb=np.empty((3,n))
    if not jet(x,mode,opts[2],full,z,c,b,jt,jc,jb):return 1.e60
    if full:
        H.fill(0.);g.fill(0.)
    cost=0.;rss=0.;used=0;pre=0;post=0;support=0
    if mode<2 and opts[4]>0.:
        for j in range(3):
            cost+=b[j]*b[j]
            if full:
                for k in range(n):
                    g[k]+=jb[j,k]*b[j]
                    for l in range(k+1):H[k,l]+=jb[j,k]*jb[j,l]
    prior_start=9 if mode==1 else n
    for k in range(prior_start,len(x)):
        cost+=x[k]*x[k]
        if full:
            g[k]+=x[k]
            H[k,k]+=1.
    if record:diagnostic.fill(0.)
    uv=np.empty(2)
    J=np.empty((2,n+11))
    for i in range(m):
        pc=body+i*pl
        model_clock=clocks and i>0
        clock=DCLOCK*x[n+i-1] if model_clock else 0.
        if abs(clock)>.020:return 1.e60
        eta=np.zeros(10)
        if pose:
            for j in range(10):eta[j]=x[pc+j]
        r=n+int(model_clock)
        order=np.empty(r+pl,np.int64)
        for j in range(n):order[j]=j
        if model_clock:order[n]=n+i-1
        for j in range(pl):order[r+j]=pc+j
        q0=np.empty(r+pl);q1=np.empty(r+pl)
        previous=used
        for k in range(f):
            if not mask[i,k]:continue
            t=times[i,k]+clock
            w=width[i] if opts[3]>0. else 0.
            seg=0
            if mode==2:
                if times[i,k]<=cut-.5*width[i]-.001:seg=0
                elif times[i,k]>=cut+T+.5*width[i]+.001:seg=2
                else:continue
            if mode==3 and times[i,k]>-.030+1.e-12:continue
            in_post=x[11] if mode==2 else 0.
            if not observe(cam[i],eta,t,w,mode,seg,in_post,z,c,jt,jc,n,full,uv,J):return 1.e60
            e0,e1=uv[0]-pix[i,k,0],uv[1]-pix[i,k,1]
            w0,w1,w2=L[i,k,0],L[i,k,1],L[i,k,2]
            a=w0*e0+w1*e1
            b1=w1*e0+w2*e1
            norm=math.sqrt(a*a+b1*b1)
            rr=1.
            if norm>hub:
                cost+=hub*(2*norm-hub)
                rr=hub/norm
            else:cost+=norm*norm
            rss+=e0*e0+e1*e1
            used+=1
            if mode==2:pre+=int(seg==0);post+=int(seg==2)
            else:pre+=int(t<z[2]);post+=int(t>z[2]+T)
            if record:
                D=diagnostic[i,k]
                D[0]=uv[0];D[1]=uv[1];D[2]=e0;D[3]=e1
                D[4]=norm;D[5]=rr
                D[6]=1.+(seg if mode==2 else int(t>=z[2])+int(t>=z[2]+T))
                if full:
                    D[7]=J[0,n];D[8]=J[1,n]
                    if D.size>9:
                        for j in range(n+11):
                            D[9+j]=J[0,j];D[9+n+11+j]=J[1,j]
            if not full:continue
            for j in range(r+pl):
                col=j if j<r else n+1+j-r
                u,v=J[0,col],J[1,col]
                if model_clock and j==n:u*=DCLOCK;v*=DCLOCK
                q0[j]=w0*u+w1*v
                q1[j]=w1*u+w2*v
            for j in range(r+pl):
                idj=order[j]
                y0,y1=q0[j]*rr,q1[j]*rr
                g[idj]+=y0*a+y1*b1
                for h in range(j+1):
                    H[idj,order[h]]+=y0*q0[h]+y1*q1[h]
        support+=int(used>previous)
    info[0]=used
    info[1]=math.sqrt(rss/max(1,used))
    info[2]=pre
    info[3]=post
    info[4]=support
    if used<5 or support<2 or pre<4 or (mode!=3 and post<4):return 1.e60
    return cost
