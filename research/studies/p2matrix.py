"""Table-driven Phase 2 comparisons. Parent random draws are shared within a panel."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from src.acquisition.panel import SIG,ROLES
from .ledger import PLAN

CLASSIC=('B1raw','B1','B2','B2clock','B3nominal','B3fixed','B3matched','Ours')
METHODS=('B1raw','B1','B2','B2clock','B3fixed','B3matched','Ours')
FLAGS=tuple('A'+''.join(v) for v in product('01',repeat=3))
SWITCHES=('Ours','NoDrag','NoBounce','NoExposure','NoBias','NoRobust','NoPose','NoFeature','IdealFeature','NoProfile')


@dataclass(frozen=True)
class Cell:
    group:str
    series:str
    level:str
    kwargs:dict
    methods:tuple
    batch:int
    n:int
    role:str='test'
    task:str='window'
    @property
    def key(self):return self.group+'_'+self.series+'_'+self.level
    def record(self):
        return dict(key=self.key,group=self.group,series=self.series,level=self.level,task=self.task,role=self.role,
                    panel=self.batch,n_per_seed=self.n,methods=list(self.methods),config=self.kwargs)


def design(budget,tiny=None):
    main=budget['core']
    n=budget['factor']
    ab=budget['ablation']
    cells=[]
    def add(group,series,level,cfg,batch,m=('Ours',),count=n,task='window',role='test'):
        if tiny:count=int(tiny);role='gate'
        cell=Cell(group,series,str(level),cfg,m,batch,count,role,task)
        assert cell.key not in [z.key for z in cells]
        cells.append(cell)
    for exact in [False,True]:
        for past in [False,True]:
            task='past' if past else 'window'
            add('C',task,'exact' if exact else 'warm',dict(known=exact),211,CLASSIC if not exact else METHODS,main,task)
    for base in (12,1,.25):
        for m in (2,3,4):
            add('V','base'+str(base),m,dict(base=base,views=m),212,METHODS)
    add('A','factors','all',{},213,FLAGS,ab)
    add('B','remove','all',{},214,SWITCHES,ab)
    for j,(name,k,grid) in enumerate([('center',3,[0,1,2,5,10]),('rotation',0,[0,.01,.02,.05,.1]),
            ('focal',6,[0,.001,.005,.01]),('principal',8,[0,.25,1,2])]):
        for val in grid:
            sig=SIG.copy()
            sig[k:k+(3 if k<6 else 2)]=val
            add('F1',name,val,dict(sig=sig.tolist()),221)
    specs=[
        ('F2','k1',[0,-.005,.005,-.02,.02]),('F2','line',[0,-1,1,-3,3,-5,5]),('F2','tilt',[0,-.02,.02,-.05,.05]),
        ('F3','residual',[0,-.25,.25,-.5,.5,-1,1]),('F3','jitter',[0,.05,.2,1]),
        ('F3','drift',[0,-10,10,-50,50]),('F3','jump',[0,-1,1]),
        ('F4','blur',[0,.25,1]),('F4','floor',[0,.25,.5,1,2]),
        ('F5','bias',[0,-.1,.1,-.25,.25]),('F5','horizontal',[0,-.5,.5,-1,1]),('F5','vertical',[0,-.5,.5,-1,1]),
        ('F6','cd',[.507,.40,.60]),('F6','spin',[0,-1000,1000,-2500,2500]),('F6','wind',[0,-2,2])]
    for group,k,grid in specs:
        names=('Ours','NoClock') if group=='F3' else ('Ours',)
        for val in grid:
            add(group,k,val,{k:val},220+int(group[-1]),names)
    for variant in ('integral','noise','joint'):
        for val in (0,.125,.5,1,2):
            add('F4',variant,val,dict(exp=val,isolate=variant),224)
    for name,values in [('contact',[4,2,6]),('e',[.75,.55,.9]),('mu',[.35,.15,.55]),
                        ('shape',[1,.75,1.25]),('slip',[0,-3,3])]:
        for fixed in (False,True):
            for val in values:
                add('F7',name+('_edge' if fixed else '_center'),val,{name:val,'fix_edge':fixed},227)
    for name in ['gap0','gap1','both']:
        for gap in [0,8,16,32,64]:
            add('O',name,gap,dict(gap0=gap,gap1=gap) if name=='both' else {name:gap},228,METHODS)
    for name,values in [('miss',[0,.1,.3,.5]),('outlier',[0,.01,.05])]:
        for val in values:
            add('O',name,val,{name:val},228,METHODS+('NoRobust',))
    for j,(a,b,x,y) in enumerate([('residual','base',[0,1],[12,1]),('exp','speed',[.125,2],[15,30]),
                        ('gap1','views',[0,32],[2,4]),('cd','angle',[.507,.60],[10,25])]):
        for i,k in product(range(2),repeat=2):
            add('I',a+'-'+b,f'{i}{k}',{a:x[i],b:y[k]},230+j,('Ours','B3matched'))
    for k,name in enumerate(['flyover','misassociation','two_contacts']):
        add('X','abnormal',name,{'anomaly':k+1},241+k,METHODS,PLAN['p2']['anomaly_per_seed'],'nonstandard')
    return cells
