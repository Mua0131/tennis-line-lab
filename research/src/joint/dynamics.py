"""Flight polynomials, physical shooting, deterministic hard factors and shared decoding.

The estimator uses a Taylor jet for quadratic drag, independent of the renderer.
The graph branch parameterizes a flight state at -40 ms. Location and velocity
nodes are eliminated by shooting, using the first descending root. The remaining
two effective spin components per segment carry Gaussian priors.
"""
import math
import numpy as np
from numba import njit, prange

jit = njit(cache=True, nogil=True)
R = .0335
G = 9.81
AREA = 1.20*np.pi*R**2/(2*.0577)
CD = .507
T = .004
K = 12
ANCHOR = -.04
SPIN_GAIN = .12


@jit
def impulse(vx,vy,vz,e,mu,sy=0.):
    x=vx-R*sy
    u=max(1.e-12,math.sqrt(x*x+vy*vy))
    k=min(.4,-mu*(1.+e)*vz/u)
    return vx-k*x,vy-k*vy,-e*vz


@jit
def sweep_value(s,x,vx,vz,wx,wz,t,axis,shift,r):
    a=x+t*s*(vx+.5*s*(wx-vx))+4*s*(1.-s)*shift
    d=t*s*(1.-s)*(-vz*(1.-s)+wz*s)
    return a-axis*math.sqrt(max(0.,d*(2*r-d)))


@jit
def edge(x,vx,vy,vz,wx,wz,t,axis,shift,sy=0.):
    dx=vx-R*sy
    norm=max(1.e-12,math.sqrt(dx*dx+vy*vy))
    shift*=dx/norm
    lo,hi=0.,1.
    # The configured monotone forward single-contact family has one inner minimum.
    c=.6180339887498949
    a,b=hi-c,lo+c
    fa=sweep_value(a,x,vx,vz,wx,wz,t,axis,shift,R)
    fb=sweep_value(b,x,vx,vz,wx,wz,t,axis,shift,R)
    for j in range(44):
        if fa<=fb:
            hi,b,fb=b,a,fa
            a=hi-c*(hi-lo)
            fa=sweep_value(a,x,vx,vz,wx,wz,t,axis,shift,R)
        else:
            lo,a,fa=a,b,fb
            b=lo+c*(hi-lo)
            fb=sweep_value(b,x,vx,vz,wx,wz,t,axis,shift,R)
    return min(x,fa,fb,sweep_value(1.,x,vx,vz,wx,wz,t,axis,shift,R))


@jit
def common(z):
    wx,wy,wz=impulse(z[3],z[4],z[5],.75,.35)
    return edge(z[0],z[3],z[4],z[5],wx,wz,T,1.,0.)


@jit
def build_arc(a,x,y,z,vx,vy,vz,cd,sy,sz):
    # Speed jet via the Cauchy product, followed by the velocity recursion.
    a[0,0],a[1,0],a[2,0]=x,y,z
    a[0,1],a[1,1],a[2,1]=vx,vy,vz
    speed=np.empty(K)
    speed[0]=math.sqrt(max(1.e-18,vx*vx+vy*vy+vz*vz))
    drag=AREA*cd
    for n in range(K-1):
        if n>0:
            val=0.
            for j in range(n+1):
                h=n-j
                val+=(j+1)*(h+1)*(a[0,j+1]*a[0,h+1]+a[1,j+1]*a[1,h+1]+a[2,j+1]*a[2,h+1])
            for j in range(1,n):
                val-=speed[j]*speed[n-j]
            speed[n]=val/(2.*speed[0])
        cx=cy=cz=0.
        for j in range(n+1):
            h=n-j+1
            w=speed[j]*h
            cx+=w*a[0,h]
            cy+=w*a[1,h]
            cz+=w*a[2,h]
        inv=1./((n+1)*(n+2))
        a[0,n+2]=(-drag*cx+(n+1)*(sy*a[2,n+1]-sz*a[1,n+1]))*inv
        a[1,n+2]=(-drag*cy+(n+1)*sz*a[0,n+1])*inv
        a[2,n+2]=(-drag*cz-(n+1)*sy*a[0,n+1]-(G if n==0 else 0.))*inv


@njit(cache=True,inline='always')
def val(a,t):
    p=a[K]
    for k in range(K-1,-1,-1):
        p=p*t+a[k]
    return p


@njit(cache=True,inline='always')
def vel(a,t):
    p=K*a[K]
    for k in range(K-1,0,-1):
        p=p*t+k*a[k]
    return p


@jit
def root(a,sign):
    """Require the physically appropriate local crossing, never return a fake root."""
    if sign*a[2,1]<.12:
        return 2.
    t=(R-a[2,0])/a[2,1]
    for _ in range(12):
        if abs(t)>.22: return 2.
        dz=vel(a[2],t)
        if sign*dz<.12: return 2.
        d=(val(a[2],t)-R)/dz
        t-=d
        if abs(d)<3.e-14: break
    if abs(val(a[2],t)-R)>1.e-8: return 2.
    return t


@jit
def shooting(x,graph,cd,out):
    for k in range(9):out[k]=x[k]
    if graph:
        tmp=np.empty((3,K+1))
        build_arc(tmp,x[0],x[1],x[2],x[3],x[4],x[5],cd,SPIN_GAIN*x[9],SPIN_GAIN*x[10])
        tau=root(tmp,-1.)
        if abs(tau)>.19: return False
        out[0],out[1],out[2]=val(tmp[0],tau),val(tmp[1],tau),ANCHOR+tau
        for k in range(3):out[3+k]=vel(tmp[k],tau)
    return True


@jit
def graph_init(z,x,cd):
    a=np.empty((3,K+1))
    build_arc(a,z[0],z[1],R,z[3],z[4],z[5],cd,0.,0.)
    for k in range(3):
        x[k]=val(a[k],ANCHOR-z[2])
        x[k+3]=vel(a[k],ANCHOR-z[2])


@jit
def coefficients(z,cd,t,sy0,sz0,sy1,sz1,out):
    x,y,_,vx,vy,vz,wx,wy,wz=z[:9]
    build_arc(out[0],x,y,R,vx,vy,vz,cd,sy0,sz0)
    build_arc(out[2],x+.5*t*(vx+wx),y+.5*t*(vy+wy),R,wx,wy,wz,cd,sy1,sz1)
    for k in range(3):
        for j in range(K+1):out[1,k,j]=0.
        out[1,k,0]=out[0,k,0]
        out[1,k,1]=out[0,k,1]
    out[1,0,2]=.5*(wx-vx)/t
    out[1,1,2]=.5*(wy-vy)/t
    out[1,2,2]=-(2*vz+wz)/t
    out[1,2,3]=(vz+wz)/(t*t)


@jit
def make_chart(x,graph,cd,z,c):
    if not shooting(x,graph,cd,z):return False
    if not (-.085<z[2]<.085 and -30.<z[5]<-.12 and .06<z[8]<30.): return False
    if abs(z[0])>5. or abs(z[1])>9.:return False
    for k in range(3,9):
        if abs(z[k])>70.:return False
    a,b=-z[5],z[8]
    s=a/(2*a-b+math.sqrt(a*a-a*b+b*b))
    if T*s*(1.-s)*(a*(1.-s)+b*s)>=R:return False
    if graph:
        coefficients(z,cd,T,SPIN_GAIN*x[9],SPIN_GAIN*x[10],SPIN_GAIN*x[11],SPIN_GAIN*x[12],c)
    else:coefficients(z,cd,T,0.,0.,0.,0.,c)
    return True


@jit
def state(c,t,duration):
    j=0 if t<0 else (1 if t<duration else 2)
    h=t-(duration if j==2 else 0.)
    return (val(c[j,0],h),val(c[j,1],h),val(c[j,2],h),
            vel(c[j,0],h),vel(c[j,1],h),vel(c[j,2],h))


@njit(cache=True,parallel=True)
def decode_batch(z):
    res=np.empty((len(z),2))
    for i in prange(len(z)):
        a=z[i]
        res[i,0]=common(a)
        res[i,1]=edge(a[0],a[3],a[4],a[5],a[6],a[8],T,1.,0.)
    return res
