"""Independent Phase 1 audit. Never writes into sealed directories."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from experiments.storage import digest,manifest,verify,parse,source_index,now
from src.contracts.io import PublicBundle,dump


def compare(x,y,tol=4e-9):
    if not np.allclose(x,y,rtol=2e-12,atol=tol,equal_nan=True):
        raise AssertionError((x,y))


def check_intervals(root,summary):
    """Direct gather + partition instead of production multinomial weights and ranked CDF."""
    info = parse(root/'tables/bootstrap.json')
    n,repeats = info['n'],info['repetitions']
    assert (n,repeats)==(6000,5000)
    records = []
    for f in [60,120,240]:
        score = f'main_{f}_1_3_index'
        row = summary.loc[score]
        x = pq.read_table(root/'scored'/(score+'.parquet')).to_pandas()
        rng = np.random.default_rng(np.random.SeedSequence(info['key']))
        samples = []
        arr = x[['displacement_mm','normal_displacement_mm','delta_error_mm']].to_numpy()
        for start in range(0,repeats,64):
            ix = rng.integers(n,size=(min(64,repeats-start),n))
            samples.append(np.stack([np.median(arr[:,i][ix],axis=1) for i in range(3)],axis=-1))
        ci = np.percentile(np.vstack(samples),[2.5,97.5],axis=0)
        for j,name in enumerate(['D_median','Dn_median','delta_median']):
            compare(ci[:,j],[row[name+'_lo'],row[name+'_hi']],1e-10)
        records.append(dict(fps=f,ordered_metrics=['D','Dn','delta'],intervals_mm=ci.T))
    return records


def direct_lstsq(root,rig,job,request,sample_indices):
    """Rebuild the original gravity system per trajectory without production algebra code."""
    times = np.asarray(request['times_s'])
    mat = np.asarray(rig['matrices'])
    pin = root/'input/pixels'/(request['pixels']+'.parquet')
    in_table = pq.read_table(pin).take(sample_indices)
    obs = in_table['uv'].to_pylist()
    result = pq.read_table(root/'predictions'/(job+'.parquet')).take(sample_indices)
    assert in_table['parent_id'].equals(result['parent_id'])
    priors = rig['readout']['ball']
    g,r = priors['g'],priors['radius']
    errors = []
    for values,row in zip(obs,result.to_pylist()):
        observations = np.array(values).reshape(2,-1,2)
        system,rhs = [],[]
        for i,P in enumerate(mat):
            for tt,px in zip(times[i],observations[i]):
                for j in [0,1]:
                    a = P[j]-px[j]*P[2]
                    system.append([*a[:3],*(tt*a[:3])])
                    rhs.append(.5*g*tt**2*a[2]-a[3])
        y = np.linalg.lstsq(system,rhs,rcond=1e-10)[0]
        roots = np.roots([-.5*g,y[5],y[2]-r])
        assert np.isreal(roots).all()
        tau = max(roots)
        xy = y[:2]+y[3:5]*tau
        err = float(np.linalg.norm(xy-[row['x_m'],row['y_m']])*1000)
        assert err<1e-6 and abs(row['contact_s']-tau)<1e-10
        errors.append(err)
    return max(errors)


def audit(root,report=False):
    final = parse(root/'complete.json')
    cert = parse(root/'accepted.json')
    assert digest(root/'accepted.json')==final['accepted_sha']
    assert source_index()==cert['source']==manifest(root/'snapshot')
    assert digest(root/'resolved.json')==cert['config_sha']
    for d,h in final['numerical_results'].items():
        listing = root/(d+'.sha256.json')
        assert digest(listing)==h
        verify(root/d,parse(listing))
    verify(root/'gate',cert['artifacts'])
    unit = list(ET.parse(root/'log/tests.xml').iter('testcase'))
    assert len(unit)==cert['unit_count'] and digest(root/'log/tests.xml')==cert['unit_xml_sha']
    assert all(not list(r) for r in unit)
    gate = parse(root/'gate/sanity.json')
    assert gate['accepted'] and gate['matched_reads']==gate['matched_valid']==9216
    assert gate['per_field_max']['max_xy_mm']<.1 and gate['derivative_blocks']==36
    assert PublicBundle.read(root/'gate/example/public')==PublicBundle.read(root/'gate/example/public',True)
    log = [parse(p) for p in sorted((root/'log').glob('0*.json'))]
    assert len(log)==6 and all(x['status']=='passed' for x in log)
    assert all(log[j]['end_utc']<=log[j+1]['start_utc'] for j in range(5))
    assert log[2]['start_utc']>=cert['accepted_at_utc']
    assert log[3]['predictions_manifest_sha256']==log[4]['prediction_manifest_sha256']==final['numerical_results']['predictions']
    print('Verified manifest, test order, public exchange and prediction freeze.',flush=True)
    truth = pd.read_parquet(root/'private/events.parquet')
    split = parse(root/'private/split.json')
    assert len(split)==len(truth)==6000 and set(x['role'] for x in split)=={'test'}
    for key in ['session_id','rally_id','parent_id']:
        assert len({s[key] for s in split})==6000
    assert truth.parent_id.tolist()==[r['parent_id'] for r in split]
    assert (truth.groupby('root').size()==2000).all()
    summary = pd.read_csv(root/'tables/pooled.csv').set_index('score')
    per_seed = pd.read_csv(root/'tables/per_seed.csv').set_index(['score','repeat'])
    ds = pd.read_csv(root/'tables/decisions.csv',dtype={'repeat':str})
    assert len(ds)==25920 and len(per_seed)==1080
    bins = ds[ds['repeat']=='pooled'].set_index(['score','target','bin_mm']).sort_index()
    records = parse(root/'scored/records.json')
    assert len(records)==len(summary)==360
    links = parse(root/'private/links.json')
    tasks = parse(root/'input/requests.json')
    assert len(tasks)==288 and len(links)==360
    lookup = {(r['cell_id'],r['method']):r for r in links}
    for r in links:
        p = r['cell_id']
        if r['method']=='tag':
            assert r['sample_id']==lookup[r['ref_cell'],'index']['sample_id']
            assert r['actual_B_s']==lookup[r['ref_cell'],'index']['actual_B_s']
        else:
            assert r['sample_id']==lookup[p,'index']['sample_id']
        inp = tasks[r['job_id']]
        dt = r['delay_s'] if r['method']!='known' else 0.
        compare(np.asarray(r['actual_B_s'])-inp['times_s'][1],dt,1e-14)
    print('Verified paired clock contrasts.',flush=True)
    nrows = 0
    sqmax = []
    rig = parse(root/'input/rig.json')
    for f in (60,120,240):
        for method in ('index','known','tag'):
            label = 'main_'+str(f)+'_1_3'
            job = lookup[label,method]['job_id']
            sqmax.append(direct_lstsq(root,rig,job,tasks[job],[0,19,1999,2000,3999,4000,5999]))
    truth_xy = truth[['x_m','y_m']].to_numpy()
    def readpred(j):
        return pd.read_parquet(root/'predictions'/(j+'.parquet'),columns=['parent_id','x_m','y_m','edge_m','contact_s','valid'])
    for j,meta in enumerate(records,1):
        name = meta['score']
        row = summary.loc[name]
        assert row.valid==row.edge_valid==row.n==6000
        pred = readpred(meta['job_id'])
        sync = readpred(meta['sync_job'])
        scores = pd.read_parquet(root/'scored'/(name+'.parquet'))
        assert all(truth.parent_id.equals(t.parent_id) for t in [pred,sync,scores])
        assert pred.valid.all() and sync.valid.all() and scores.valid.all()
        xy = pred[['x_m','y_m']].to_numpy()
        ref = sync[['x_m','y_m']].to_numpy()
        error = np.hypot(*(xy-truth_xy).T)*1000
        dist = np.hypot(*(xy-ref).T)*1000
        change = error-1000*np.hypot(*(ref-truth_xy).T)
        nshift = abs(xy[:,0]-ref[:,0])*1000
        compare(dist,scores.displacement_mm)
        compare(nshift,scores.normal_displacement_mm)
        compare(change,scores.delta_error_mm)
        compare(error,scores.error_mm)
        values = dict(D=dist,Dn=nshift,delta=change,xy=error,normal=abs(xy[:,0]-truth_xy[:,0])*1000,
                      along=abs(xy[:,1]-truth_xy[:,1])*1000,edge=abs(pred.edge_m-truth.edge_m).to_numpy()*1000,
                      time=abs(pred.contact_s-truth.contact_s).to_numpy()*1000)
        for k,v in values.items():
            keys = [k+'_'+item for item in ['mean','median','rmse','p95','max']]
            compare([np.average(v),np.median(v),np.linalg.norm(v)/len(v)**.5,np.percentile(v,95),max(v)],
                    row[keys].astype(float).to_numpy())
        for seed in truth.root.unique():
            rep = per_seed.loc[(name,seed)]
            compare([rep.xy_median,rep.D_median],[np.median(v[truth.root==seed]) for v in [error,dist]])
        for target,actual,estimated in [('swept',truth.edge_m,pred.edge_m),('center',truth.x_m,pred.x_m),
                                        ('center_as_edge',truth.edge_m,pred.x_m)]:
            a = abs(actual.to_numpy())*1000
            miss = ((actual<=1e-12)!=(estimated<=1e-12)).to_numpy()
            for b,sel in [('all',a>=0),('[0,5)',a<5),('[5,20)',(a>=5)&(a<20)),('[20,50]',(a>=20)&(a<=50)),
                          ('(50,100]',(a>50)&(a<=100)),('(100,inf)',a>100)]:
                v = bins.loc[(name,target,b)]
                assert v.n==v.valid==sel.sum() and v.wrong==miss[sel].sum()
                compare(v.error_pct,100*miss[sel].mean())
        nrows += len(pred)
        if j%120==0:
            print('Independent rescore',j,flush=True)
    intervals = check_intervals(root,summary)
    stats = dict(checked_at=now(),run_id=final['run_id'],unit_count=len(unit),ideal_reads=gate['matched_reads'],
        paired_rows=nrows,rows_per_group=len(truth),groups=len(records),per_root_rows=len(per_seed),
        rechecked_bin_rows=len(bins),lstsq_checks=7*len(sqmax),max_lstsq_disagreement_mm=max(sqmax),
        bootstrap_direct=intervals,checks_passed=True)
    if report:
        folder = root/'report'
        for f in (folder/'figures').glob('*.png'):
            with Image.open(f) as pic:
                assert min(pic.info['dpi'])>=299.9 and pic.size[0]>2000
            for ext in ['.pdf','.svg']:
                assert f.with_suffix(ext).stat().st_size>3000
        stats['figures'] = len(list((folder/'figures').glob('*.png')))
        assert stats['figures']>=4
        text = (folder/'Phase1.html').read_text(encoding='utf-8')
        assert all(f"{v:.2f}" in text for v in summary.loc[['main_60_1_3_index','main_120_1_3_index',
                                                           'main_240_1_3_index'],'D_median'])
        assert 'PROPOSED_NOT_RUN' not in text
    return stats


if __name__=='__main__':
    if not __debug__:
        sys.exit('Use Python without -O')
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--numeric-only',action='store_true')
    args = p.parse_args()
    stats = audit(args.folder,not args.numeric_only)
    out = args.folder/('verified_numerical.json' if args.numeric_only else 'verified.json')
    dump(out,stats)
    print('PASS',out,stats['paired_rows'],'rows',stats['max_lstsq_disagreement_mm'],'mm')
