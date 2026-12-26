"""Public-only estimator boundary and method registry."""
import numpy as np
import time
from dataclasses import dataclass,replace
from src.acquisition.public import Public,finite
from .initialize import propose_batch,boundaries
from .dynamics import CD,decode_batch
from .factors import dimension,DCLOCK
from .optim import optimize,final_system
from .reliability import weights,Reliability

ERROR={0:'ok',1:'insufficient_incoming',2:'outgoing_or_turn',3:'no_bracket',
       4:'invalid_support_or_state',5:'ill_conditioned',6:'excess_rms',7:'invalid_branch',8:'unfinished'}
STAT=['observations','rms_px','before','after','views','initial_cost','cost','accepted_steps','trials',
      'stop_code','pivot_ratio','candidates','profile_gap','remaining_step','open_mm','open_ms']


@dataclass(frozen=True)
class Method:
    name:str='Ours'
    coupled:bool=True
    clock:bool=True
    angular:bool=True
    camera:bool=True
    drag:bool=True
    bounce:bool=True
    shutter:bool=True
    bias:bool=True
    robust:bool=True
    weighting:bool=True
    graph:bool=False
    raw:bool=False
    triangle:int=-1
    oracle:bool=False
    past:bool=False
    exact:bool=False
    profile:bool=True
    huber:float=2.5
    cap:int=14
    rms:float=16.
    pivot:float=1.e9

    def tuned(self,settings):
        return replace(self,**{k:settings[k] for k in ('huber','cap','rms','pivot')})

    @property
    def mode(self):
        if self.past:return 3
        if self.graph:return 1
        return 0 if self.coupled else 2

    def options(self):
        return np.array([self.clock and not self.exact,self.camera,CD if self.drag else 0.,
                         self.shutter,self.bounce,self.huber if self.robust else 1.e10,
                         self.cap,self.rms,self.pivot,self.profile],dtype=np.float64)


def registry(name):
    if name=='Ours':return Method()
    if name in ('B1raw','B1'):
        return Method(name,triangle=int(name=='B1'),clock=False,weighting=False,raw=name=='B1raw',
                      camera=False,robust=False,bounce=False,shutter=False)
    if name in ('B2','B2clock'):
        return Method(name,coupled=False,clock=name=='B2clock',angular=False,camera=False,
                      weighting=False,shutter=False,robust=False,bounce=False,bias=False)
    if name in ('B3nominal','B3fixed','B3matched'):
        return Method(name,clock=name=='B3matched',angular=False,graph=True,raw=name=='B3nominal',
                      weighting=False,shutter=False,bias=False)
    if name.startswith('A') and len(name)==4 and not set(name[1:])-set('01'):
        return Method(name,coupled=name[1]=='1',clock=name[2]=='1',angular=name[3]=='1')
    flags={'NoDrag':'drag','NoBounce':'bounce','NoExposure':'shutter','NoBias':'bias',
           'NoRobust':'robust','NoPose':'camera','NoFeature':'weighting','IdealFeature':'oracle',
           'NoClock':'clock','NoDirection':'angular','NoProfile':'profile'}
    if name not in flags:raise KeyError(name)
    return Method(name,**{flags[name]:name=='IdealFeature'})


@dataclass(slots=True)
class Result:
    session:np.ndarray
    z:np.ndarray
    d:np.ndarray
    code:np.ndarray
    dt:np.ndarray
    state:np.ndarray
    stats:np.ndarray
    diagnostics:np.ndarray
    # timings remain outside the immutable scientific payload
    timing:dict
    @property
    def ok(self):return self.code==0
    def arrays(self):
        return {k:getattr(self,k) for k in self.__slots__ if k!='timing'}
    def subset(self,idx):return Result(**{k:v[idx].copy() for k,v in self.arrays().items()},timing=self.timing.copy())
    def save(self,path):np.savez(path,**self.arrays())
    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as d:return cls(**dict(d),timing={})


def prepare(public,method,model):
    if type(public)!=Public:raise TypeError('Estimator accepts only a validated Public record')
    p=public.past() if method.past else public
    prior=p.warm.mean(-1) if not method.raw else np.zeros_like(p.width)
    times=p.time+prior[...,None]
    if method.past:
        active=p.valid&(times<=-.030)
        p=replace(p,valid=active,u=np.where(active[...,None],p.u,0.),
                  feature=np.where(active[...,None],p.feature,0.))
    y,L=weights(p,model,method.angular,method.bias,method.weighting,method.oracle)
    return p,times,y,L,prior


def estimate(public,method,model=None):
    start=time.perf_counter()
    if model is None:model=Reliability.constant()
    p,times,y,L,prior=prepare(public,method,model)
    options=method.options()
    tic=time.perf_counter()
    proposal,code=propose_batch(p.camera,y,p.valid,times,options[2],method.triangle if method.triangle>=0 else 2,method.past)
    cuts=boundaries(p.camera,y,times,p.width,p.valid,proposal,code,options[2]) if method.mode==2 else proposal[:,2].copy()
    mid=time.perf_counter()
    z,fails,state,info,diag=optimize(p.camera,p.valid,times,p.width,y,L,proposal,code,cuts,method.mode,
                                    options,method.triangle>=0)
    at=time.perf_counter()
    d=decode_batch(z)-p.line[:,None]
    d[fails!=0]=0.
    dt=prior.copy()
    n=dimension(method.mode)
    if options[0]>0:dt[:,1:]+=DCLOCK*state[:,n:n+p.valid.shape[1]-1]
    for v in (z,d,dt,state,info,diag):finite(v)
    tm=dict(total_s=time.perf_counter()-start,preprocess_s=tic-start,init_s=mid-tic,refine_s=at-mid)
    return Result(p.session.copy(),z,d,fails,dt,state,info,diag,tm)


def curvature(public,method,model,result):
    if method.mode!=0:raise ValueError('Uncertainty limited to full event reconstruction')
    p,times,y,L,prior=prepare(public,method,model)
    H,D=final_system(p.camera,p.valid,times,p.width,y,L,result.state,result.ok,method.mode,method.options())
    if np.any(D[...,0]<-1.e30):raise ValueError('Invalid final normal system')
    return H,D,L
