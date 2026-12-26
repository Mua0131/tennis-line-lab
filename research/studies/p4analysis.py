"""Paired contrasts between allocation arms. All draws are at parent-session level."""
import sys
from pathlib import Path
import numpy as np
from src.inference.conformal import interval,policy,TARGETS,calibrate
from src.inference.coverage import refits
from src.statistics.score import compare,summary
from src.statistics.paired import NA,limits,describe_diff
from .p3analysis import boot,add_stats,new_tables,slice_data
from .p4design import EXTRA,SEEDS,DOMAINS4,P
from .p3run import record_folder,load_score
from .records import read_np
from .ledger import NBOOT,log,digest,parse,write_rows,put,check_idx,receipt,read_rows


def differential(x,y,l1,l2,meta,B):
    z=compare(x,y,B,meta,expanded=False)
    v=x['eligible']&y['eligible']
    if meta.get('primary',False):z=compare(x,y,B,meta,expanded=True)
    for method,key in [('MahalanobisCP','xy'),('EdgeCP','edge')]:
        b1,h1,size1=interval(x,method,95,l1)
        b2,h2,size2=interval(y,method,95,l2)
        describe_diff(z,key+'_coverage_diff',h1.astype(float)-h2,v,B,-1.)
        describe_diff(z,key+'_size_diff',size1-size2,b1&b2,B,-1.)
    a=policy(x,'cp',l1)[0];b=policy(y,'cp',l2)[0]
    describe_diff(z,'auto_diff',(a!=0).astype(float)-(b!=0),np.ones(len(a),bool),B,-1.)
    describe_diff(z,'total_missed_diff',((a!=0)&x['sign_error']).astype(float)-((b!=0)&y['sign_error']),np.ones(len(a),bool),B,-1.)
    # Denominators differ at deployment, including at a shared percentile if a tie occurs.
    left,m=B.sample(x['sign_error'],a!=0,-1.)
    right,n=B.sample(y['sign_error'],b!=0,-1.)
    z['auto_risk_diff']=x['sign_error'][a!=0].mean()-y['sign_error'][b!=0].mean() if (a!=0).any() and (b!=0).any() else NA
    z['auto_risk_diff_lo'],z['auto_risk_diff_hi']=limits((left-right)[m&n])
    return z


def grab(x,keys):
    return {name:x[name] for name in keys}


def analysis(run,proxy=None,nb=NBOOT):
    home=proxy or run/'phase4'
    if not proxy:check_idx(home/'numerical_code.json')
    assert parse(home/'numeric.json')['cal']==digest(home/'cal_lock.json')
    t=home/'tables' if not proxy else home/('test_tables_'+str(__import__('time').time_ns()))
    curves=t/'curves'
    curves.mkdir(parents=True,exist_ok=False)
    cfg=parse(home/'cal_lock.json')['thresholds']
    models=parse(home/'models/arms.json')
    plan=read_rows(home/'models/plan.csv')
    costs=read_rows(home/'models/fit_costs.csv')
    maxbase=max(r['base'] for r in models)
    maxnew=max(r['new'] for r in models)
    primary={r['method']:r['name'] for r in models if r['base']==maxbase and r['new'] in (0,maxnew)
             and r['comparison']=='attempts'}
    assert len(primary)==5
    tables=new_tables()
    tables.update(pairs=[],pair_seed=[],risk_pairs=[],common=[],budget_curve=[],resolved_cost=[])
    y=load_score(home,'cal','Reference',primary['Base'])
    Bcal=boot(y,411701,nb)
    ref={}
    for g in models:
        name=g['name']
        y=load_score(home,'cal','Reference',name)
        for seed in SEEDS:
            check=calibrate(slice_data(y,y['root']==seed))
            assert cfg[name][str(seed)]['cal']==check
            for tt in [90,95]:
                for k,z in check[str(tt)].items():
                    tables['quantiles'].append(dict(model=name,seed=seed,nominal=tt,score=k,m=z['n'],k=z['k'],
                         unbounded=z['unbounded'],q=NA if z['unbounded'] else z['value']))
        if name in primary.values():
            ref[name]=refits(y,Bcal)
    del Bcal
    for k,domain in enumerate(DOMAINS4):
        base=load_score(home,'sealed',domain,primary['Base'])
        B=boot(base,411710+k,nb)
        draws={};outs={};quick={};riskpts={}
        for j,model in enumerate(models):
            name=model['name']
            x=load_score(home,'sealed',domain,name)
            assert np.array_equal(base['id'],x['id'])
            main=name in primary.values()
            z=dict(domain=domain,arm=model['method'],base=model['base'],new=model['new'],model=name)
            draws[name]=add_stats(tables,x,z,B,cfg[name],curves,ref=ref.get(name),rich=main,
                                  levels=TARGETS if main else [95],by_seed=True)
            def last(table,**terms):
                return next(z for z in reversed(tables[table]) if z['model']==name and all(z[a]==b for a,b in terms.items()))
            w=last('summary');e=last('coverage',method='EdgeCP',nominal=95)
            q=last('coverage',method='MahalanobisCP',nominal=95);u=last('policy',policy='cp')
            selected=[r for r in costs if r['name']==name]
            quick[name]={**grab(w,['n','valid','edge_p95','edge_p95_lo','edge_p95_hi','edge_mean','normal_mean','time_mean','wrong_rate']),
                'mean_total_used':np.mean([float(a['total_used']) for a in selected]),'mean_charge':np.mean([float(a['consumed_labels']) for a in selected]),
                'edge_coverage':e['coverage'],'edge_width':e['size_mean'],'pos_coverage':q['coverage'],'pos_area':q['size_mean'],
                'auto_share':u['coverage'],'auto_risk':u['risk'],'review_rate':u['review']}
            for target in P['targets']:
                point=last('matched',policy='cp',target=target)
                riskpts[name,target]=point
                quick[name]['risk_'+str(int(100*target))]=point.get('risk',NA)
            outs[name]=x
            if (j+1)%8==0:log(run,f'P4 metrics {domain} {j+1}/{len(models)}')
        for row in plan:
            tables['budget_curve'].append(dict(domain=domain,**row,**quick[row['name']]))
            if k==0:
                for cost in costs:
                    if cost['name']==row['name']:
                        tables['resolved_cost'].append({**row,**cost})
        common=np.logical_and.reduce([outs[n]['ok'] for n in primary.values()])
        for arm,name in primary.items():
            x=outs[name]
            tables['common'].append(summary(x,dict(domain=domain,arm=arm,model=name),mask=common,B=B))
            parts=[read_np(record_folder(home,'sealed',domain,s)/'predictions'/(name+'.cov.npz')) for s in SEEDS]
            for source in ['detector','calibration','clock','contact','all','laplace']:
                M=np.concatenate([p[source] for p in parts])[x['eligible']].mean(axis=0)
                tables['sources'].append(dict(domain=domain,arm=arm,source=source,x_var=M[0,0],y_var=M[1,1],d_var=M[2,2],t_var=M[3,3]))
            del parts
        # Cache identical comparisons shared between fixed, scaled and effective schedules.
        reuse={};cached={}
        for comparison in ['attempts','effective']:
            for curve in ('scaled','fixed'):
                for n in sorted({int(q['base']) for q in plan}):
                    cells={a['method']:a['name'] for a in plan if a['comparison']==comparison and a['curve']==curve and int(a['base'])==n}
                    pairs=[('Targeted','Random'),('Targeted','Stratified'),('Targeted','Base'),('Stratified','Random'),('Random','Base')]
                    if comparison=='attempts':pairs.append(('NoUpdate','Base'))
                    for treatment,reference in pairs:
                        left,right=cells[treatment],cells[reference]
                        main=n==maxbase and comparison=='attempts' and curve=='scaled'
                        x,y=outs[left],outs[right]
                        meta=dict(domain=domain,base=n,curve=curve,comparison=comparison,treatment=treatment,
                                  reference=reference,model=left,control=right,primary=main)
                        if (left,right) not in reuse:
                            diff=differential(x,y,cfg[left],cfg[right],dict(primary=main),B)
                            reuse[left,right]=diff
                        tables['pairs'].append({**reuse[left,right],**meta})
                        if main:
                            for seed in SEEDS:
                                xx=slice_data(x,x['root']==seed);yy=slice_data(y,y['root']==seed)
                                if seed not in cached:cached[seed]=boot(xx,412200+k*10+SEEDS.index(seed),nb)
                                tables['pair_seed'].append(differential(xx,yy,{str(seed):cfg[left][str(seed)]},
                                    {str(seed):cfg[right][str(seed)]},{**meta,'seed':seed},cached[seed]))
                        for target in P['targets']:
                            lp=riskpts[left,target];rp=riskpts[right,target]
                            attain=lp['reachable'] and rp['reachable']
                            z=dict(**meta,target=target,reachable=attain)
                            if attain:
                                xx,v=draws[left][target];yy,u=draws[right][target]
                                z.update(risk_left=lp['risk'],risk_right=rp['risk'],share_left=lp['coverage'],
                                         share_right=rp['coverage'],diff=lp['risk']-rp['risk'],boot_usable=int((v&u).sum()))
                                z['diff_lo'],z['diff_hi']=limits((xx-yy)[v&u])
                            tables['risk_pairs'].append(z)
        log(run,f'P4 analysis {domain} complete')
        del outs,B,cached
    for row in tables['budget_curve']:
        if row['domain']=='Reference' or row['curve']!='scaled' or row['comparison']!='attempts':continue
        baseline=next(q for q in tables['budget_curve'] if q['domain']=='Reference' and q['name']==row['name'])
        metrics=('edge_p95','wrong_rate','edge_coverage','edge_width','pos_coverage','pos_area','auto_share','auto_risk')
        tables['versus_id'].append(dict(domain=row['domain'],model=row['name'],reference='Reference',
                   **{k+'_diff':row[k]-baseline[k] if row[k]!=NA and baseline[k]!=NA else NA for k in metrics}))
    for name,rows in tables.items():write_rows(t/(name+'.csv'),rows)
    receipt(t,'statistics.json',dict(analysis=digest(Path(__file__)),resampling='within seed, paired by session',
                        draws=nb,primary=primary,table_counts={k:len(z) for k,z in tables.items()}))


if __name__=='__main__':
    if len(sys.argv)>2:analysis(Path(sys.argv[1]),Path(sys.argv[2]),60)
    else:analysis(Path(sys.argv[1]))
