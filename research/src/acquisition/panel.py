"""Session-keyed latent draws. Only this module and evaluation use restricted labels."""
from dataclasses import dataclass,replace
import numpy as np
from scipy.spatial.transform import Rotation
from .render import render,set_contact
from .public import Public

SEEDS=(732601,732602,732603)
ROLES={'fit':1,'mine':2,'dev':3,'cal':4,'test':5,'shift':6,'hard_test':7,'gate':8}
WIDTH,HEIGHT=1920,1080
CAMERAS=np.array([[6,-6,4],[6,6,4],[1,-8,5],[1,8,5]],float)
TIMES=np.arange(-12.,13.)/120.
SIG=np.array([.02,.02,.02,2.,2.,2.,.001,.001,.25,.25])
CATEGORIES=('under5','fast','long','offset','gap','narrow')
BUCKETS=np.array([0.,5.,20.,50.,100.,150.])
FPS=120.


def session_ids(phase,role,panel,seed,start,n):
    if not (2<=phase<=4 and 0<=panel<100000 and start>=0 and start+n<1000000):raise ValueError('bad block')
    ix=SEEDS.index(seed)
    return (((phase*10+ROLES[role])*100000+panel)*10+ix)*1000000+np.arange(start,start+n,dtype=np.int64)


@dataclass(slots=True)
class Draw:
    uid:np.ndarray
    traj:np.ndarray
    pose:np.ndarray
    timing:np.ndarray
    pix:np.ndarray
    miss:np.ndarray
    warm:np.ndarray
    def subset(self,idx):
        return Draw(*(getattr(self,k)[idx].copy() for k in self.__slots__))


def draws(phase,role,panel,seed,n,start=0):
    uid=session_ids(phase,role,panel,seed,start,n)
    traj=np.empty((n,16))
    pose=np.empty((n,4,10))
    timing=np.empty((n,4,28))
    pix=np.empty((n,4,25,7))
    miss=np.empty((n,4,25,2))
    warm=np.empty((n,4,24))
    for i in range(n):
        def rng(stream):
            return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                [seed,phase,ROLES[role],panel,start+i,0,stream])))
        traj[i]=rng(1).random(16)
        pose[i]=rng(2).standard_normal((4,10))
        t=rng(3)
        timing[i,:,:3]=t.random((4,3))
        timing[i,:,3:]=t.standard_normal((4,25))
        pix[i]=rng(4).standard_normal((4,25,7))
        miss[i]=rng(5).random((4,25,2))
        warm[i]=rng(6).standard_normal((4,24))
    return Draw(uid,traj,pose,timing,pix,miss,warm)


def rig(centers):
    z=np.array([-1.,0.,.7])-centers
    z/=np.linalg.norm(z,axis=-1,keepdims=True)
    x=np.cross(z,[0.,0.,1.])
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    cam=np.empty((*x.shape[:-1],21))
    cam[...,:9]=np.stack([x,np.cross(z,x),z],axis=-2).reshape(*x.shape[:-1],9)
    cam[...,9:12]=centers
    cam[...,12:]=[1200.,1200.,960.,540.,-.05,.01,.0002,-.0001,0.]
    return cam


def perturb(cam,noise,sd,k1,tilt):
    n,m=cam.shape[:2]
    est=cam.copy()
    d=noise*sd
    dr=Rotation.from_rotvec(np.deg2rad(d[:,:,:3].reshape(-1,3))).as_matrix().reshape(n,m,3,3)
    est[:,:,:9]=(dr@cam[:,:,:9].reshape(n,m,3,3)).reshape(n,m,9)
    est[:,:,9:12]+=d[:,:,3:6]*.001
    est[:,:,12:14]*=1+d[:,:,6:8]
    est[:,:,14:16]+=d[:,:,8:10]
    est[:,:,16]+=k1
    if tilt:
        r=Rotation.from_rotvec(np.deg2rad([tilt,0.,0.])).as_matrix()
        est[:,:,9:12]=est[:,:,9:12]@r
        est[:,:,:9]=(est[:,:,:9].reshape(n,m,3,3)@r).reshape(n,m,9)
    return est


def make_truth(U,cfg):
    n=len(U)
    d=U[:,0]*5.
    if 'near' in cfg:
        d=np.where(cfg['near'],U[:,0],1.+U[:,0]*4.)
    g=np.zeros((n,20))
    g[:,15]=np.interp(d,np.arange(6),BUCKETS)*.001*np.where(U[:,1]<.5,-1.,1.)
    g[:,1]=6.*U[:,2]-3.
    g[:,2]=cfg.get('tb',.040*U[:,3]-.020)
    speed=cfg.get('speed',15.+15.*U[:,4])
    angle=np.deg2rad(cfg.get('angle',10.+15.*U[:,5]))
    az=np.deg2rad(40.*U[:,6]-20.)
    g[:,3]=speed*np.cos(angle)*np.cos(az)
    g[:,4]=speed*np.cos(angle)*np.sin(az)
    g[:,5]=-speed*np.sin(angle)
    g[:,9]=.004
    g[:,10]=.507
    g[:,13]=1.
    g[:,17:19]=[.75,.35]
    set_contact(g,True)
    g[:,9]=np.asarray(cfg.get('contact',4.))*.001
    g[:,10]=cfg.get('cd',.507)
    g[:,11]=np.asarray(cfg.get('spin',0.))*np.pi/30.
    g[:,12]=cfg.get('wind',0.)
    g[:,13]=cfg.get('shape',1.)
    g[:,14]=np.asarray(cfg.get('slip',0.))*.001
    g[:,16]=cfg.get('anomaly',0)
    g[:,17]=cfg.get('e',.75)
    g[:,18]=cfg.get('mu',.35)
    g[:,19]=speed
    set_contact(g,bool(cfg.get('fix_edge',False)))
    return g


@dataclass(slots=True)
class Hidden:
    g:np.ndarray
    camera:np.ndarray
    t:np.ndarray
    uv:np.ndarray
    ideal_feature:np.ndarray
    tag:np.ndarray
    def arrays(self):return {k:getattr(self,k) for k in self.__slots__}
    def subset(self,idx):return Hidden(*(v[idx].copy() for v in self.arrays().values()))


def replace_time(p,h):
    return replace(p,time=h.t.copy(),warm=np.zeros_like(p.warm))


def panel(draw,views=2,**cfg):
    """Build a condition without changing any draw. Delays in frames, exposures in ms."""
    n,m=len(draw.uid),views
    U=draw.traj
    g=make_truth(U,cfg)
    centers=np.broadcast_to(CAMERAS[:m],(n,m,3)).copy()
    centers[:,1,1]=np.asarray(cfg.get('base',12.))-6.
    cam=rig(centers)
    ideal=cfg.get('ideal',False)
    sig=np.array(cfg.get('sig',SIG),float)
    if ideal:sig*=0.
    est=perturb(cam,draw.pose[:,:m],sig,cfg.get('k1',0.),cfg.get('tilt',0.))
    timing=draw.timing[:,:m]
    phase=timing[:,:,0]-.5
    phase[:,0]=0.
    if cfg.get('sync',False):phase[:]=0.
    mid=TIMES[None,None,:]+phase[:,:,None]/FPS
    width=(.125+.375*timing[:,:,2])*.001
    if 'exp' in cfg:width[:]=np.broadcast_to(np.asarray(cfg['exp']).reshape(-1,1)*.001,(n,m))
    if ideal and not cfg.get('integrated',False):width.fill(0.)
    jitter=(0. if ideal else .05)*.001
    t=mid+timing[:,:,3:]*jitter
    # Additional label jitter interventions keep the sampled UV and physical midpoint fixed.
    delta=(timing[:,:,1]-.5)*.5/FPS
    delta[:,0]=0.
    if ideal:delta.fill(0.)
    pubtime=mid-delta[:,:,None]
    warm=delta[:,:,None]+draw.warm[:,:m]*np.sqrt(6)*.001
    warm[:,0,:]=0.
    if 'residual' in cfg:
        # Prescribe true minus corrected midpoint without changing physical phase.
        dt=np.asarray(cfg['residual']).reshape(-1,1)/FPS
        pubtime[:,1:,:]=mid[:,1:,:]-warm[:,1:,:].mean(-1)[:,:,None]-dt[:,:,None]
    if 'jitter' in cfg:
        pubtime-=timing[:,:,3:]*(np.asarray(cfg['jitter'])*.001-jitter)
    if 'drift' in cfg:
        # End of 60 s after initial sync. The two ancillary flashes are audited separately.
        pubtime[:,1:]-=(60.+mid[:,1:])*cfg['drift']*1.e-6
    if 'jump' in cfg:pubtime[:,1:]-=(mid[:,1:]>=0.)*cfg['jump']/FPS
    if ideal or cfg.get('known',False):
        pubtime=t.copy()
        warm.fill(0.)
    rend=render(g,cam,np.ascontiguousarray(t),width)
    uv=rend[...,:2].copy()
    u=rend[...,2:4]
    v=np.stack([-u[...,1],u[...,0]],-1)
    L=rend[...,4]
    vis=rend[...,5]
    sd=0. if ideal else cfg.get('floor',.5)
    gain=0. if ideal else cfg.get('blur',.25)
    bias=cfg.get('bias',0.)
    z=draw.pix[:,:m]
    base=sd**2/np.maximum(.05,vis)
    y=uv+((np.sqrt(base+gain*L**2/12)*z[...,0]+bias*L)[...,None]*u+
          (np.sqrt(base)*z[...,1])[...,None]*v)
    y[:,1,:,0]+=cfg.get('horizontal',0.)
    y[:,1,:,1]+=cfg.get('vertical',0.)
    misses=draw.miss[:,:m]
    outlier=misses[...,1]<cfg.get('outlier',0.)
    y+=outlier[...,None]*9*z[...,5:7]
    mask=(vis>0)&(misses[...,0]>=(0 if ideal else cfg.get('miss',.05)))
    mask&=np.all((y>=-.5)&(y<[1919.5,1079.5]),axis=-1)
    for k in range(m):
        gap=np.asarray(cfg.get('gap'+str(k),0.)).reshape(-1,1)*.0005
        mask[:,k]&=np.abs(t[:,k]-g[:,2,None])>=gap
    proxy=np.zeros((n,m,25,5))
    a=np.arctan2(u[...,1],u[...,0])+.08*z[...,2]
    proxy[...,0],proxy[...,1]=np.cos(a),np.sin(a)
    proxy[...,2]=np.where(L<1.e-8,0.,np.maximum(0.,L+.2*z[...,3]))
    proxy[...,3]=np.clip(vis+.06*z[...,4],.01,1.)
    proxy[...,4]=proxy[...,3]/(1+proxy[...,2]/10.)
    truef=np.concatenate([u,L[...,None],vis[...,None],(vis/(1+L/10.))[...,None]],axis=-1)
    if ideal:proxy=truef.copy()
    y[~mask]=0.
    proxy[~mask]=0.
    truef[~mask]=0.
    line=np.full(n,float(cfg.get('line',0.))*.001)
    h=Hidden(g,cam,t,uv,truef,np.stack([vis,outlier.astype(float),misses[...,0]],axis=-1))
    p=Public(draw.uid.copy(),est,y,pubtime,width,mask,proxy,warm,line)
    return p,h


def augmented(draw,groups):
    """P4 reference, challenge or proposal sampling. No true group label enters Public."""
    u=draw.traj
    return dict(near=groups[:,0],speed=15.+15.*u[:,4]+15.*groups[:,1],
                exp=np.where(groups[:,2],1.+u[:,7],.125+.375*u[:,7]),
                residual=np.where(u[:,8]>.5,1.,-1.)*np.where(groups[:,3],.5+.5*u[:,9],.16*u[:,9]),
                gap1=np.where(groups[:,4],16.+48.*u[:,10],0.),
                base=np.where(groups[:,5],1.,12.),fix_edge=True)
