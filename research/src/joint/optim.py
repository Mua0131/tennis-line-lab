"""Small batch LM. Eliminate each independent camera block, then solve motion + clocks."""
import numpy as np
import math
from numba import njit,prange
from .dynamics import jit,K,CD,T,R,impulse,common,graph_init
from .factors import dimension,units,linear,curve,DCLOCK
from .initialize import chol,solve


@jit
def reduce_system(H,g,body,lam):
    """Block Schur elimination on a symmetric matrix stored by lower triangle."""
    n=len(g)
    M=H.copy();b=-g
    for j in range(n):M[j,j]+=lam*max(.1,H[j,j])
    nc=(n-body)//10
    block=np.empty((10,10))
    W=np.empty((nc,body+1,10))
    step=np.zeros(n)
    for i in range(nc):
        st=body+i*10
        for j in range(10):
            for k in range(j+1):block[j,k]=M[st+j,st+k]
        if not chol(block):return step,1.e30,False
        for k in range(body+1):
            for j in range(10):W[i,k,j]=M[st+j,k] if k<body else b[st+j]
            solve(block,W[i,k])
        for j in range(body):
            for l in range(10):
                t=M[st+l,j]
                b[j]-=t*W[i,body,l]
                for k in range(j+1):M[j,k]-=t*W[i,k,l]
    lower=M[:body,:body].copy()
    if not chol(lower):return step,1.e30,False
    mn=1.e30;mx=0.
    for j in range(body):
        step[j]=b[j]
        mn=min(mn,lower[j,j])
        mx=max(mx,lower[j,j])
    solve(lower,step)
    for i in range(nc):
        for j in range(10):
            v=W[i,body,j]
            for k in range(body):v-=W[i,k,j]*step[k]
            step[body+10*i+j]=v
    return step,(mx/mn)**2,True


@jit
def total_dim(mode,m,opts):
    return dimension(mode)+int(opts[0]>0)*(m-1)+10*m*int(opts[1]>0)


@jit
def launch(proposal,mode,m,opts):
    x=np.zeros(total_dim(mode,m,opts))
    for j in range(min(dimension(mode),12)):x[j]=proposal[j]
    if mode==1:
        x[9:13]=0.
        graph_init(proposal,x,opts[2])
    return x


@jit
def refine(x,cam,mask,times,width,pix,L,mode,cut,opts,diagnostic,info,stat):
    n=dimension(mode)
    body=n+int(opts[0]>0)*(len(cam)-1)
    scale=units(mode)
    H=np.empty((len(x),len(x)));g=np.zeros(len(x))
    test=x.copy()
    lam=1.e-4
    cap=int(opts[6])
    stop=1;steps=0;tries=0
    # Screen alternative integer exposures under exactly the same objective.
    count=1;gap=0.
    if opts[0] and opts[9]:
        main=linear(x,cam,mask,times,width,pix,L,mode,cut,opts,False,False,H,g,diagnostic,info)
        for ic in range(1,len(cam)):
            j=n+ic-1
            best=main;chosen=0.;nextbest=1.e60
            for direction in (-1.,1.):
                x[j]=direction/120./DCLOCK
                z=linear(x,cam,mask,times,width,pix,L,mode,cut,opts,False,False,H,g,diagnostic,info)
                count+=1
                if z<best:
                    nextbest=best;best=z;chosen=x[j]
                else:nextbest=min(nextbest,z)
            main=best
            x[j]=chosen
            diff=min(1.e8,nextbest-best)
            gap=diff if ic==1 else min(gap,diff)
    for step in range(cap):
        cost=linear(x,cam,mask,times,width,pix,L,mode,cut,opts,True,False,H,g,diagnostic,info)
        if cost>=1.e55 or not math.isfinite(cost):return 4
        if step==0:stat[0]=cost
        changed=False
        for trial in range(7):
            dx,ratio,ok=reduce_system(H,g,body,lam)
            tries+=1
            if not ok:
                lam*=10.
                continue
            mx=0.
            for j in range(len(x)):
                test[j]=x[j]+dx[j]*(scale[j] if j<n else 1.)
                mx=max(mx,abs(dx[j]))
            if mx<3.e-8:
                stop=0
                break
            nc=linear(test,cam,mask,times,width,pix,L,mode,cut,opts,False,False,H,g,diagnostic,info)
            if nc<cost and math.isfinite(nc):
                x[:]=test[:]
                steps+=1
                changed=True
                lam=max(1.e-10,.2*lam)
                if cost-nc<1.e-10*(1.+cost) or mx<5.e-7:stop=0
                break
            lam=min(1.e8,lam*8.)
        if stop==0:break
        if not changed:
            stop=2
            break
    cost=linear(x,cam,mask,times,width,pix,L,mode,cut,opts,True,True,H,g,diagnostic,info)
    if cost>=1.e55 or not math.isfinite(cost):return 4
    dx,ratio,ok=reduce_system(H,g,body,0.)
    stat[1],stat[2],stat[3],stat[4]=cost,steps,tries,stop
    stat[5],stat[6],stat[7]=min(1.e30,ratio),count,gap
    stat[8]=np.max(np.abs(dx)) if ok else 0.
    if not ok or ratio>opts[8]:return 5
    if info[1]>opts[7]:return 6
    if abs(x[2])>.075 and mode!=1:return 7
    if stop!=0 and stat[8]>1.25:return 8
    return 0


@njit(cache=True,parallel=True,nogil=True)
def optimize(cam,mask,times,width,pix,L,start,init_code,cuts,mode,opts,read_only):
    N,m,f=mask.shape
    n=dimension(mode)
    k=total_dim(mode,m,opts)
    final=np.zeros((N,k))
    output=np.zeros((N,9));codes=np.zeros(N,np.int32)
    diag=np.zeros((N,m,f,9))
    stats=np.zeros((N,16))
    for i in prange(N):
        seed=start[i].copy()
        if init_code[i] and not (init_code[i]==2 and mode in (0,1) and not read_only):
            codes[i]=init_code[i]
            continue
        if mode!=3 and (seed[8]<=0 or seed[8]>22. or np.max(np.abs(seed[6:8]))>55.):
            seed[6],seed[7],seed[8]=impulse(seed[3],seed[4],seed[5],.75,.35)
        x=launch(seed,mode,m,opts)
        cut=max(-.043,min(.043,cuts[i]))
        if read_only:
            H=np.empty((1,1));g=np.zeros(1)
            cost=linear(x,cam[i],mask[i],times[i],width[i],pix[i],L[i],mode,cut,opts,False,True,H,g,diag[i],stats[i,:5])
            stats[i,5]=min(1.e50,cost);stats[i,6]=stats[i,5]
            if cost>1.e55:codes[i]=4
        else:
            codes[i]=refine(x,cam[i],mask[i],times[i],width[i],pix[i],L[i],mode,cut,opts,diag[i],stats[i,:5],stats[i,5:14])
        if codes[i]!=0:continue
        z=np.empty(9);c=np.empty((3,3,K+1));b=np.empty(3)
        if not curve(x,mode,opts[2],z,c,b) or abs(z[2])>.075:
            codes[i]=7
            continue
        if mode==2:
            dx=x[9]-x[0]-.5*T*(x[3]+x[6]);dy=x[10]-x[1]-.5*T*(x[4]+x[7])
            stats[i,14]=math.sqrt(dx*dx+dy*dy)*1000.
            stats[i,15]=(x[11]-x[2]-T)*1000.
        output[i]=z;final[i]=x
    return output,codes,final,stats,diag


@njit(cache=True,parallel=True,nogil=True)
def final_system(cam,mask,times,width,pix,L,states,ok,mode,opts):
    N,m,f=mask.shape
    dim=states.shape[1]
    n=dimension(mode)
    H=np.zeros((N,dim,dim))
    D=np.zeros((N,m,f,9+2*(n+11)))
    for i in prange(N):
        if not ok[i]:continue
        g=np.empty(dim);info=np.empty(5)
        cost=linear(states[i],cam[i],mask[i],times[i],width[i],pix[i],L[i],mode,0.,opts,True,True,H[i],g,D[i],info)
        if not (cost<1.e55):D[i,0,0,0]=-1.e40
        for j in range(dim):
            for k in range(j):H[i,k,j]=H[i,j,k]
    return H,D
