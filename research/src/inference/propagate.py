"""Local inference given public records. Physical units outside the standardized solver.

Each session is independent. Column blocks of effective input noise contain:
frame localization (2 per frame), shared pose (10 per view), shared relative
clock (one per nonreference view) plus independent jitter, material (5 per event).
A material change affects the measured image *and* the true edge. The cross term
must be retained before squaring the response. No hidden trajectory enters here.
"""
from dataclasses import dataclass
import numpy as np
from numba import njit,prange
from src.joint.dynamics import jit,common,edge,coefficients,impulse,K,T,CD,state
from src.joint.factors import DCLOCK,QX,QW,units
from src.joint.camera import project
from src.joint.engine import curvature
NOMINAL=np.array([.004,.75,.35,1.,0.])
CONTACT_SD=np.array([.0002,.02,.02,.04,.0005])
SOURCES=('detector','calibration','clock','contact','all')


@jit
def _image(c,cam,eta,t,w,T1):
    J=np.empty((2,13))
    if w<1.e-12:
        x,y,z,_,_,_=state(c,t,T1)
        a,b,ok=project(cam,eta,x,y,z,J)
        return a,b
    lo=t-.5*w
    end=t+.5*w
    u=v=0.
    for j in range(3):
        hi=min(end,0. if j==0 else (T1 if j==1 else end))
        if hi<=lo:continue
        for l in range(3):
            s=.5*(hi+lo)+.5*(hi-lo)*QX[l]
            x,y,z,_,_,_=state(c,s,T1)
            a,b,ok=project(cam,eta,x,y,z,J)
            wt=QW[l]*(hi-lo)/w*.5
            u+=a*wt;v+=b*wt
        lo=hi
    return u,v


@njit(cache=True,parallel=True,nogil=True)
def perturb_material(z,cam,eta,t,w,valid,step=1.e-3):
    """Central differencing in prior SD units. Returns px and mm per SD."""
    n,m,f=valid.shape
    U=np.zeros((n,m,f,2,5))
    E=np.zeros((n,5))
    G=np.zeros((n,9))
    for i in prange(n):
        c=np.empty((3,3,K+1))
        for k in range(6):
            # Jacobian of the frozen incoming-only decoder, not fitted outgoing velocity.
            q=z[i].copy()
            h=units(0)[k]*step
            q[k]+=h;plus=common(q)
            q[k]-=2*h
            G[i,k]=(plus-common(q))*1000./(2.*step)
        for k in range(5):
            q=z[i].copy()
            for sign in (-1.,1.):
                v=NOMINAL.copy();v[k]+=sign*step*CONTACT_SD[k]
                t1,e,mu,axis,slip=v
                q[6],q[7],q[8]=impulse(q[3],q[4],q[5],e,mu)
                E[i,k]+=sign*edge(q[0],q[3],q[4],q[5],q[6],q[8],t1,axis,slip)*1000./(2.*step)
                if k>=3:continue
                coefficients(q,CD,t1,0.,0.,0.,0.,c)
                for j in range(m):
                    for l in range(f):
                        if not valid[i,j,l]:continue
                        dt=t[i,j,l]-q[2]
                        if dt+.5*w[i,j]<=0:continue
                        a,b=_image(c,cam[i,j],eta[i,j],dt,w[i,j],t1)
                        U[i,j,l,0,k]+=sign*a/(2*step)
                        U[i,j,l,1,k]+=sign*b/(2*step)
    return U,E,G


def schur(H):
    """Marginalize all except the two target coordinates. No damping added."""
    F=H[:,:2,:2]-H[:,:2,2:]@np.linalg.solve(H[:,2:,2:],H[:,2:,:2])
    return np.linalg.inv(.5*(F+F.swapaxes(1,2)))*400.


def local_map(p,method,model,a):
    n,m,f=p.valid.shape
    if not a.ok.all() or not (method.mode==0 and method.clock and method.camera and not method.exact):
        raise ValueError('Requires valid, joint, adjustable camera/clock states')
    H,D,L=curvature(p,method,model,a)
    r=H.shape[1]
    assert r==9+m-1+10*m
    # Schur and selected inverse rows must agree, including nuisance calibration covariance.
    J=D[...,9:].reshape(n,m,f,2,20)
    A=np.zeros((n,m,f,2,r))
    A[...,:9]=J[...,:9]
    for j in range(m):
        if j:A[:,j,:,:,8+j]=DCLOCK*J[:,j,:,:,9]
        A[:,j,:,:,8+m+10*j:8+m+10*(j+1)]=J[:,j,:,:,10:]
    eta=a.state[:,8+m:].reshape(n,m,10)
    U,E,G=perturb_material(a.z,p.camera,eta,p.time+a.dt[:,:,None],p.width,p.valid)
    W=L[...,[0,1,1,2]].reshape(n,m,f,2,2)
    R=W@W*D[...,5,None,None]
    B=np.zeros((n,4,r))
    B[:,0,0]=20.;B[:,1,1]=20.;B[:,2,:9]=G;B[:,3,2]=1.
    # Columns of K are the influence of one raw pixel. Rows are x,y,d in mm and t in ms.
    F=np.linalg.solve(H,B.swapaxes(1,2)).swapaxes(1,2)
    C=schur(H)
    lap=F@B.swapaxes(1,2)
    err=np.max(np.abs(lap[:,:2,:2]-C),axis=(1,2))
    if np.any(err>2.e-6*(1+np.max(np.abs(C),axis=(1,2)))):raise ArithmeticError('Schur verification')
    lap[:,:2,:2]=C
    K0=(F@A.reshape(n,-1,r).swapaxes(1,2)).reshape(n,4,m,f,2)
    K=np.einsum('nomfi,nmfij->nomfj',K0,R,optimize=True)
    det=np.zeros((n,m,f,2,2))
    X=p.feature[p.valid]
    _,var=model.predict(X)
    det[p.valid]=np.stack((X[:,0],-X[:,1],X[:,1],X[:,0]),axis=1).reshape(-1,2,2)*np.sqrt(var)[:,None,:]
    kp=K.reshape(n,4,-1)
    ka=kp@A[...,8+m:].reshape(n,-1,10*m)
    kd=np.einsum('nomfi,nmfij->nomfj',K,det,optimize=True).reshape(n,4,-1)
    k0=np.einsum('nomfi,nmfi->nomf',K,D[...,7:9],optimize=True)
    kclock=np.concatenate((DCLOCK*k0[:,:,1:].sum(-1),.00005*k0.reshape(n,4,-1)),axis=2)
    kc=kp@U.reshape(n,-1,5)
    kc[:,2]-=E
    return (kd,ka,kclock,kc),lap,err,K,G


def predict_cov(p,method,model,a,chunk=256):
    """Returned arrays are finite. A false flag represents no bounded set, never a zero radius."""
    if not np.array_equal(p.session,a.session):raise ValueError('pairing')
    n=len(a.session)
    out={k:np.zeros((n,4,4)) for k in SOURCES+('laplace',)}
    out.update(schur_error=np.zeros(n),usable=np.zeros(n,dtype=bool))
    active=np.flatnonzero(a.ok)
    for j in range(0,len(active),chunk):
        idx=active[j:j+chunk]
        matrices,lap,err,_,_=local_map(p.subset(idx),method,model,a.subset(idx))
        for k,x in zip(SOURCES[:-1],matrices,strict=True):
            out[k][idx]=x@x.swapaxes(1,2)
        cov=sum(out[k][idx] for k in SOURCES[:-1])
        out['all'][idx]=cov
        out['laplace'][idx]=lap
        out['schur_error'][idx]=err
        ok=np.ones(len(idx),bool)
        for x in (lap,cov):
            w=np.linalg.eigvalsh(x[:,:2,:2])
            ok&=(w[:,0]>0.)&(x[:,2,2]>0.)&(x[:,3,3]>0.)
        out['usable'][idx]=ok
    for x in out.values():
        if not np.isfinite(x).all():raise ValueError('Bad numerical covariance')
    return out
