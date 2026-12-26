"""Frozen before P4 dev, calibration and evaluation. No import from P3 cases or sealed analysis.

Drawing unit = one independent parent session. Reference and hard use independent
Bernoulli bits with design.yaml probabilities. The order of bits is also the
sparse backoff order from right to left, deleting geometry, gap, ... until >=12.
Equal attempts: same public input criteria for a labelled frame model, requiring
at least 4 valid detections per camera, at least 4 before -25 ms and at least 4
after 25 ms across views. No solver success or private label is an acceptance
criterion. Equal effective: within each reference budget truncate in attempt
order to the minimum accepted count across the three augmentation arms.

Shared independent base prefixes and paired evaluation. Each new trajectory has
a different id. Use four fractions crossed with +0.5*n or +2000 independent
attempts; identical configurations have one physical fit. The negative control
pays the targeted acquisition budget but ignores all additional labels. Every
arm receives its own marginal calibration on the same disjoint cal sessions.
NoUpdate is physically run again at full budget and checked prediction-for-
prediction. The slope of interest is change in a frozen measurement model with
sample allocation. Frozen solver and regularizer, no outcome selection.

Directional gate: a separate 1000-session-per-seed reference panel; report
nominal, controlled exact times + exact cameras + no bias correction + nominal
contact, and zero noise. Controlled panel retains detector noise and occlusion.
For pooled, <30 m/s and >=30 m/s groups, test signed x and signed horizontal
error along the incoming heading. Require all three roots with common sign and
99 percent within-seed cluster intervals excluding zero and >1 mm absolute
sample means. No control or development labels enter the fit or recalibration.

Primary comparison Targeted minus Random at 4000 base and 2000 extra attempts.
Estimate marginal paired contrasts for each deployment panel plus same-budget
stratified and base comparisons. Include risk at the same attainable automation,
CP area and width, coverage, failure cost. Bootstrap is conditional on fitted
measurement models; report per-root figures and no power claims for training
variability. All other budgets are descriptive. Do not pool the shifted panel.
"""
import numpy as np
from itertools import product
from src.acquisition.panel import CATEGORIES,SEEDS,draws,augmented,panel,ROLES
from .ledger import PLAN

P=PLAN['p4']
BITS=np.array(list(product([0,1],repeat=6)),dtype=np.int8)
LABELS=tuple(''.join(map(str,a)) for a in BITS)
EXTRA=('Random','Stratified','Targeted')
MINE=('B1','B2','B3matched','Ours')
DOMAINS4=('Reference','Hard','Anchor')
ROLE4={'Reference':'test','Hard':'hard_test','Anchor':'shift'}


def prob(bits):
    b=np.asarray(bits,float)
    if b.shape!=(6,) or np.any(b<=0.) or np.any(b>=1.):raise ValueError('Invalid probabilities')
    q=np.prod(np.where(BITS,b,1.-b),axis=1)
    assert abs(q.sum()-1.)<1.e-12
    return q


REF=prob(P['challenge_probability'])
HARD=prob(P['challenge_stress'])


def allocation(codes,failed):
    if codes.shape!=failed.shape or np.any(codes<0) or np.any(codes>=len(BITS)):raise ValueError()
    n=np.bincount(codes,minlength=64)
    bad=np.bincount(codes[failed],minlength=64)
    estimated=np.zeros(64)
    groups=[]
    for h in range(64):
        k=6
        while True:
            match=np.arange(64)//2**(6-k)==h//2**(6-k)
            den=n[match].sum();num=bad[match].sum()
            if den>=P['sparse_min_n'] or k==0:break
            k-=1
        r=(num+1.)/(den+2.)
        estimated[h]=r
        groups.append(dict(cell=LABELS[h],h=h,n=n[h],failed=bad[h],kept_bits=k,pooled_n=den,pooled_bad=num,
                           smooth=r,reference=REF[h],hard=HARD[h],even=1./64.))
    q=P['exploration']*REF+P['failure_fraction']*REF*estimated/(REF@estimated)
    if abs(q.sum()-1.)>1.e-12 or np.any(q<P['exploration']*REF):raise ArithmeticError()
    for j,x in enumerate(q):groups[j]['targeted']=q[j]
    return q,groups


def stream(seed,role,index,n,q,balanced=False):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,4,ROLES[role],index,0,0,8])))
    if balanced:
        return np.concatenate([rng.permutation(64) for i in range((n+63)//64)])[:n]
    return rng.choice(64,size=n,p=q)


def source(seed,role,index,n,q=REF,balanced=False,anchor=False):
    d=draws(4,role,index,seed,n)
    cells=stream(seed,role,index,n,q,balanced)
    if anchor:
        cfg={}
        cells.fill(-1)
    else:cfg=augmented(d,BITS[cells])
    return d,cells,cfg


def usable(p):
    t=p.time+p.warm.mean(-1)[:,:,None]
    mask=p.valid
    return (mask.sum(2).min(1)>=4)&((mask&(t<-.025)).sum((1,2))>=4)&((mask&(t>.025)).sum((1,2))>=4)


def plans(base_counts,extra_counts):
    """Single shared prefix, two curves, equal-effective companion. Model names never encode labels."""
    rows=[]
    for n,k in zip(base_counts,extra_counts):
        for curve,j in [('scaled',k),('fixed',extra_counts[-1])]:
            for method in ['Base',*EXTRA,'NoUpdate']:
                add=0 if method=='Base' else j
                name=f'{method}_{n}_{add}'
                rows.append(dict(method=method,base=n,new=add,curve=curve,comparison='attempts',name=name))
    return rows


def budget(tiny=0):
    return ([int(P['fit']*z) for z in P['base_fractions']],list(P['extra_attempts_by_base'])) if not tiny else ([32,64],[16,32])
