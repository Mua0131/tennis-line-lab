"""Aggregate P2. Only handles records carrying complete input/prediction receipts."""
import numpy as np
from itertools import product,combinations
from pathlib import Path
import sys,time
from .ledger import parse,PLAN,SEEDS,write_rows,put,receipt,check_idx,now,log,digest,read_rows
from .records import frozen,block,read_np,scorepath
from .p2matrix import design,FLAGS
from src.statistics.paired import Clusters,NA
from src.statistics.score import pooled,calls,summary,compare,failure_codes


def scores(run,c,name):
    out=[]
    for s in SEEDS:
        f=scorepath(run,c,s,name)
        assert digest(f)==parse(block(run,c,s)/'done.json')['files']['scores/'+f.name]
        q=read_np(f)
        assert len(q['id'])==c.n and (q['root']==s).all()
        out.append(q)
    return out


def joint(x,B,meta,masks=None):
    masks=masks if masks is not None else [a['ok'] for a in x]
    m=np.logical_and.reduce(masks)
    return [summary(v,dict(meta,method=k),m) for k,v in x.items()]


def contrast(row,x,w,key,mask,q,B):
    vals=[np.asarray(v[key],float) for v in x]
    name=key+('_p95' if q>0 else '_mean')
    value=(sum(c*float(np.quantile(u[mask],q) if q>0 else np.mean(u[mask]))
               for c,u in zip(w,vals,strict=True)) if mask.any() else NA)
    row[name]=value
    row[name+'_lo'],row[name+'_hi'],row['usable']=B.contrast(vals,mask,w,q)


def factor_effects(measures,labels,B,meta):
    m=np.logical_and.reduce([v['ok'] for v in measures])
    d=len(labels);n=len(measures)
    assert 2**d==n
    levels=list(product((-1,1),repeat=d))
    out=[]
    for r in range(1,d+1):
        for dims in combinations(range(d),r):
            name='*'.join(labels[j] for j in dims)
            weights=[np.prod([z[j] for j in dims])/2**(d-r) for z in levels]
            row=dict(**meta,effect=name,n=len(m),common=int(m.sum()))
            contrast(row,measures,weights,'edge',m,.95,B)
            contrast(row,measures,weights,'edge',m,-1.,B)
            contrast(row,measures,weights,'xy',m,.95,B)
            contrast(row,measures,weights,'time',m,-1.,B)
            contrast(row,[dict(fail=~v['ok']) for v in measures],weights,'fail',np.ones_like(m),-1.,B)
            out.append(row)
    return out


def summarized(run):
    r=run/'phase2';dest=r/'tables'
    rec=parse(r/'numeric.json')
    check_idx(r/'numerical_code.json')
    assert rec['sessions_hash']==digest(r/'sessions.csv')
    cfg=frozen(run)
    cells=design(cfg['budget'])
    assert len(cells)==rec['conditions']
    outputs={k:[] for k in ('summary','per_seed','decisions','decisions_by_seed','failures','common_valid',
        'paired','paired_by_seed','ablation','interactions','anomalies','velocity_decoder','data_integrity')}
    b=None;active=None;baseline={};interest=[]
    count=0;seen=0
    for i,c in enumerate(cells):
        m0=dict(condition=c.key,group=c.group,series=c.series,level=c.level,task=c.task,
                view_count=c.kwargs.get('views',2))
        if active!=(c.batch,c.n):
            b=None
            active=c.batch,c.n
            baseline={}
        items={};units={}
        for k in c.methods:
            xs=scores(run,c,k)
            seen+=sum(len(t['id']) for t in xs)
            a=pooled(xs)
            count+=1
            items[k]=a
            units[k]=xs
            v=a['ok']
            meta=dict(m0,method=k)
            if c.group=='X':
                outputs['anomalies'].append(dict(**meta,n=len(v),accepted=int(v.sum()),rejected=int((~v).sum()),
                    accept_rate=float(v.mean()),median_reported_t_ms=float(np.median(a['event_ms'][v])) if v.any() else NA,
                    selected_earlier=int((v&(a['event_ms']<0)).sum()),selected_later=int((v&(a['event_ms']>=0)).sum())))
                outputs['failures'].append(failure_codes(a,meta))
                continue
            if b is None:
                b=Clusters(a['root'],seed=530000+c.batch,B=PLAN['bootstrap'])
            for s,small in zip(SEEDS,xs):
                per=dict(meta,seed=s)
                outputs['per_seed'].append(summary(small,per))
                outputs['decisions_by_seed']+=calls(small,per)
            outputs['summary'].append(summary(a,meta,B=b))
            outputs['decisions']+=calls(a,meta)
            outputs['failures'].append(failure_codes(a,meta))
            if c.group in ['C','V','A','B','O'] and c.task!='past':
                item=dict(**meta,n=len(v),valid=int(v.sum()))
                for label in ('edge','native'):
                    item[label+'_p95']=float(np.quantile(a[label][v],.95)) if v.any() else NA
                    item[label+'_mae']=float(np.mean(a[label][v])) if v.any() else NA
                    key='actual' if label=='edge' else 'side'
                    item[label+'_wrong']=int((v&((a[key]<=1.e-9)!=a['true_in'])).sum())
                item['native_minus_common_p95_lo'],item['native_minus_common_p95_hi'],_=b.contrast([a['native'],a['edge']],v,[1,-1])
                outputs['velocity_decoder'].append(item)
        if c.group=='X':continue
        if any(not np.array_equal(a['id'],q['id']) for q in items.values()):raise ValueError('method pairing')
        outputs['data_integrity'].append(dict(**m0,n=len(a['id']),methods=len(items),min_uid=int(a['id'].min()),
                                         max_uid=int(a['id'].max()),unique=int(len(np.unique(a['id'])))))
        if len(c.methods)>1:
            masks=[v['ok'] for k,v in items.items() if k!='B1raw' and k!='IdealFeature']
            core={k:x for k,x in items.items() if k!='B1raw' and k!='IdealFeature'}
            outputs['common_valid']+=joint(core,b,m0,masks)
        if c.group=='A':
            outputs['ablation']+=factor_effects([items[k] for k in FLAGS],PLAN['p2']['ablation_order'],b,m0)
        if c.group=='I':
            if c.level=='00':interest=[]
            interest.append(items)
            if c.level=='11':
                for k in c.methods:
                    outputs['interactions']+=factor_effects([d[k] for d in interest],c.series.split('-'),b,
                                                           dict(group=c.group,series=c.series,method=k))
        pairs=[]
        if c.group in ('C','V','O'):
            pairs.extend([('Ours',k) for k in c.methods if k!='Ours'])
        if c.group=='B':pairs.extend([(k,'Ours') for k in c.methods if k!='Ours'])
        if c.group=='A':pairs.extend([(k,'A111') for k in c.methods if k!='A111'])
        if c.group=='F3':pairs.append(('NoClock','Ours'))
        for left,right in pairs:
            pp=dict(**m0,treatment=left,reference=right,contrast='methods',reference_level=c.level)
            outputs['paired'].append(compare(items[left],items[right],b,pp,expanded=c.group in ('C','V','A','B','O')))
            if c.group=='C' and left=='Ours' and right in ('B3matched','B3fixed'):
                for si,s in enumerate(SEEDS):
                    b0=Clusters(units[left][si]['root'],seed=30300+si,B=PLAN['bootstrap'])
                    outputs['paired_by_seed'].append(compare(units[left][si],units[right][si],b0,dict(pp,seed=s)))
        if c.group.startswith('F') or c.group in ('V','O'):
            for k in c.methods:
                refkey=(c.series,k)
                if refkey not in baseline:
                    baseline[refkey]=(c.level,items[k])
                else:
                    level,a0=baseline[refkey]
                    pp=dict(**m0,treatment=k,reference=k,contrast='levels',reference_level=level)
                    outputs['paired'].append(compare(items[k],a0,b,pp,expanded=True))
        if i%15==0:log(run,f'P2 paired analysis {i+1}/{len(cells)}')
    assert seen==rec['scores']
    for k,v in outputs.items():write_rows(dest/(k+'.csv'),v)
    receipt(dest,'statistics.json',dict(paired_prediction_rows=seen,pooled_method_cells=count,bootstrap=PLAN['bootstrap'],
                                          output_rows={k:len(v) for k,v in outputs.items()}))
    log(run,'P2 tables and bootstrap complete')


if __name__=='__main__':summarized(Path(sys.argv[1]))
