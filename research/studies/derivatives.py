"""Independent centered differences of all new smooth observation and factor derivatives."""
import numpy as np
from experiments.gradients import check,run as p1_derivatives
from src.config import load
from src.joint.camera import project
from src.joint.dynamics import graph_init,impulse,K,T,CD
from src.joint.factors import dimension,units,observe,jet,DCLOCK,curve
from src.joint.optim import launch,reduce_system
from src.acquisition.panel import rig,CAMERAS
from src.joint.engine import registry


def differential():
    cfg=load()
    out=p1_derivatives(cfg)
    opts=cfg['acceptance']
    gen=np.random.default_rng(411120)
    cam=rig(CAMERAS)
    for i in range(4):
        eta=gen.normal(size=10)
        p=gen.normal([0.,.1,.3],[.1,.5,.05])
        def eval_cam(step):
            J=np.empty((2,13))
            u,v,ok=project(cam[i],eta+step[3:],*(p+step[:3]),J)
            assert ok
            return np.array([u,v])/1200.,J/1200.
        out.append(check(f'updated_pose_{i}',lambda s:eval_cam(s)[0],eval_cam(np.zeros(13))[1],
            np.ones(13),['X','Y','Z','rx','ry','rz','Cx','Cy','Cz','fx','fy','cx','cy'],opts,gen))
    for mode in range(4):
        n=dimension(mode)
        for slow in [0,1]:
            w=np.array([.013,.8,-.005,9. if slow else 23.,-2.,-9.0 if slow else -6.3,0.,0.,0.,.04,.79,-.001])
            w[6:9]=np.asarray(impulse(*w[3:6],.75,.35))+[.06,-.1,.19]
            eta=gen.normal(size=10)
            x=launch(w,mode,2,registry('Ours').options())[:n]
            if mode==1:x[9:13]=[.15,-.25,.08,.8]
            scales=units(mode)
            def block(step,analytic,dt=-.041,width=.0012):
                z=np.empty(9);c=np.zeros((3,3,K+1));b=np.empty(3)
                jt=np.empty(n);jc=np.empty((n,3,3,K+1));jb=np.empty((3,n))
                valid=jet(x+scales*step[:n],mode,CD,analytic,z,c,b,jt,jc,jb)
                assert valid
                y=np.empty(2);J=np.empty((2,n+11))
                ok=observe(cam[slow],eta+step[n+1:],w[2]+dt+DCLOCK*step[n],width,mode,2 if dt>T else 0,
                           x[11]+scales[11]*step[11] if mode==2 else 0.,z,c,jt,jc,n,analytic,y,J)
                assert ok
                if not analytic:return np.r_[y/1200.,b/10.]
                J[:,n]*=DCLOCK
                return np.vstack((J/1200.,np.pad(jb/10.,((0,0),(0,11)))))
            times=[(-.060,0.),(-.022,.001)]
            if mode<=2:times.extend([(.043,0.),(.084,.002)])
            if mode<=1:times.extend([(-.0002,.001),(.0018,0.),(.002,.002),(.0037,.0012),(.002,.009)])
            labels=['state'+str(i) for i in range(n)]+['clock','rx','ry','rz','Cx','Cy','Cz','fx','fy','cx','cy']
            for dt,ex in times:
                name=f'active_{mode}_{slow}_{dt}_{ex}'
                fun=lambda s:block(s,False,dt,ex)
                out.append(check(name,fun,block(np.zeros(n+11),True,dt,ex),
                                 np.ones(n+11),labels,opts,gen))
    return out


def check_schur():
    rng=np.random.default_rng(8532)
    records=[]
    for m in (2,3,4):
        for n in (6,9,12,13):
            size=n+m-1
            dim=size+10*m
            H=np.eye(dim)
            for c in range(m):
                J=np.zeros((60,dim))
                J[:,:size]=rng.normal(size=(60,size))
                a=size+10*c
                J[:,a:a+10]=rng.normal(size=(60,10))
                H+=J.T@J
            b=rng.normal(size=dim)
            for lam in (0.,.01,.2):
                step,p,ok=reduce_system(np.tril(H),b,size,lam)
                assert ok
                K0=H+lam*np.diag(np.maximum(.1,np.diag(H)))
                delta=float(np.linalg.norm(step-np.linalg.solve(K0,-b),np.inf))
                assert delta<1.e-10
                records.append(dict(m=m,n=n,damping=lam,delta_inf=delta))
    return records


if __name__=='__main__':
    out=differential()
    print(len(out),max(min(r['ratio'] for r in t['records']) for t in out))
    print('schur',max(x['delta_inf'] for x in check_schur()))
