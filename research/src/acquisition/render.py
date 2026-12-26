"""Independent sensor simulator. Uniform RK4 with cubic Hermite dense output.
Quadrature subdivides at impact and release. No estimator trajectory jets are used.
"""
import math
import numpy as np
from numba import njit,prange
from src.joint.dynamics import R,G,AREA,impulse,edge,jit
from src.joint.camera import pin

GN,GW=np.polynomial.legendre.leggauss(5)
STEP=.002
NT=95


@njit(cache=True,inline='always')
def derivative(u,v,w,cd,spin,wind):
    a,b,c=u,v-wind,w
    vel=math.sqrt(a*a+b*b+c*c)
    k=-cd*AREA*vel
    mag=math.sqrt(a*a+c*c)
    sy=(1. if spin>0 else -1.) if spin!=0 else 0.
    lift=.1*AREA*vel*vel*sy/max(mag,1.e-14)
    return k*a+lift*c,k*b,k*c-lift*a-G


@jit
def dense(g,b):
    for side in range(2):
        dt=STEP*(2*side-1)
        x=g[0]+side*.5*g[9]*(g[3]+g[6])
        y=g[1]+side*.5*g[9]*(g[4]+g[7])
        z=R
        u,v,w=g[3+3*side],g[4+3*side],g[5+3*side]
        cd,spin,wind=g[10],g[11],g[12]
        if side==1 and spin!=0:spin+=-(g[6]-g[3])/(R*(2./3.))
        for j in range(NT):
            b[side,j,0],b[side,j,1],b[side,j,2]=x,y,z
            b[side,j,3],b[side,j,4],b[side,j,5]=u,v,w
            a1,b1,c1=derivative(u,v,w,cd,spin,wind)
            a2,b2,c2=derivative(u+.5*dt*a1,v+.5*dt*b1,w+.5*dt*c1,cd,spin,wind)
            a3,b3,c3=derivative(u+.5*dt*a2,v+.5*dt*b2,w+.5*dt*c2,cd,spin,wind)
            a4,b4,c4=derivative(u+dt*a3,v+dt*b3,w+dt*c3,cd,spin,wind)
            x+=dt*(u+dt*(a1+a2+a3)/6.)
            y+=dt*(v+dt*(b1+b2+b3)/6.)
            z+=dt*(w+dt*(c1+c2+c3)/6.)
            u+=dt*(a1+2*a2+2*a3+a4)/6.
            v+=dt*(b1+2*b2+2*b3+b4)/6.
            w+=dt*(c1+2*c2+2*c3+c4)/6.


@njit(cache=True,inline='always')
def interp(b,t,side):
    a=t/STEP
    j=min(NT-2,int(a))
    s=a-j
    h=s*s*(3.-2*s)
    p=(2*side-1)*STEP*s*(1-s)
    l=(1.-s)*p
    r=-s*p
    return ((1.-h)*b[side,j,0]+h*b[side,j+1,0]+l*b[side,j,3]+r*b[side,j+1,3],
            (1.-h)*b[side,j,1]+h*b[side,j+1,1]+l*b[side,j,4]+r*b[side,j+1,4],
            (1.-h)*b[side,j,2]+h*b[side,j+1,2]+l*b[side,j,5]+r*b[side,j+1,5])


@jit
def point(b,g,t):
    dt=t-g[2]
    mode=g[16]
    if mode==1:
        # Flyover, single smooth flight entirely above the plane.
        return g[0]+dt*g[3],g[1]+dt*g[4],.64+.5*dt-.5*G*dt*dt
    if mode==2:
        # Misassociated second track after trigger.
        if t>=0.:return -.42+dt*.6*g[3],g[1]+.55-dt*g[4],.26+.8*dt
    if mode==3:
        # Two contacts for a slowly rolling/skipping ball, second at +40ms.
        s=t+.04
        z=R+(.5*G*s*(.08-s) if 0.<=s<=.08 else
             ((-.65*s-.5*G*s*s) if s<0 else .24*(s-.08)-.5*G*(s-.08)**2))
        return g[0]+4.*t,g[1]+.2*t,z
    if dt<0:return interp(b,-dt,0)
    if dt>=g[9]:return interp(b,dt-g[9],1)
    s=dt/g[9]
    return (g[0]+dt*(g[3]+.5*s*(g[6]-g[3])),
            g[1]+dt*(g[4]+.5*s*(g[7]-g[4])),
            R+dt*(1.-s)*(g[5]*(1.-s)-s*g[8]))


@jit
def exposure(b,g,c,t,width):
    if width<1.e-12:
        x,y,z=point(b,g,t)
        u,v,w=pin(c,x,y,z)
        return u,v,1.,0.,0.,(1. if -.5<=u<1919.5 and -.5<=v<1079.5 and w>0 else 0.)
    l=t-.5*width
    end=t+.5*width
    U=V=UU=UV=VV=S=0.
    x0,y0,z0=point(b,g,l)
    x1,y1,z1=point(b,g,end)
    u0,v0,_=pin(c,x0,y0,z0)
    u1,v1,_=pin(c,x1,y1,z1)
    for j in range(3):
        r=min(end,g[2] if j==0 else (g[2]+g[9] if j==1 else end))
        if r<=l:continue
        for k in range(5):
            t0=.5*(r+l)+.5*(r-l)*GN[k]
            x,y,z=point(b,g,t0)
            u,v,w=pin(c,x,y,z)
            if w<=0 or u<-.5 or u>=1919.5 or v<-.5 or v>=1079.5: continue
            m=GW[k]*(r-l)/width*.5
            du,dv=u-u0,v-v0
            S+=m;U+=m*du;V+=m*dv
            UU+=m*du*du;UV+=m*du*dv;VV+=m*dv*dv
        l=r
    if S<=1.e-12:return 0.,0.,1.,0.,0.,0.
    U/=S;V/=S
    a,d,h=UU/S-U*U,VV/S-V*V,UV/S-U*V
    phi=.5*math.atan2(2*h,a-d)
    qx,qy=math.cos(phi),math.sin(phi)
    if qx*(u1-u0)+qy*(v1-v0)<0:qx=-qx;qy=-qy
    length=math.sqrt(max(0.,6.*(a+d+math.sqrt((a-d)**2+4*h*h))))
    return U+u0,V+v0,qx,qy,length,min(1.,S)


@njit(cache=True,nogil=True,parallel=True)
def render(g,cams,times,exp):
    n,m,f=times.shape
    ans=np.empty((n,m,f,6))
    for i in prange(n):
        b=np.empty((2,NT,6))
        dense(g[i],b)
        for j in range(m):
            for k in range(f):
                r=exposure(b,g[i],cams[i,j],times[i,j,k],exp[i,j])
                for a in range(6):ans[i,j,k,a]=r[a]
    return ans


@njit(cache=True,nogil=True,parallel=True)
def set_contact(g,align):
    for i in prange(len(g)):
        a=g[i]
        vx,vy,vz=a[3],a[4],a[5]
        wx,wy,wz=impulse(vx,vy,vz,a[17],a[18],a[11])
        a[6],a[7],a[8]=wx,wy,wz
        d=edge(0.,vx,vy,vz,wx,wz,a[9],a[13],a[14],a[11])
        if align:a[0]=a[15]-d
        else:a[15]=a[0]+d
