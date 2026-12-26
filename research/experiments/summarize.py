"""Pre-specified estimates, paired percentile intervals and conditional classification totals."""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.config import Key
from src.eval.bootstrap import Bootstrap,bounds
from src.eval.metrics import counts,stats,BINS
from src.contracts.io import dump
from .storage import parse,verify,manifest

FIELDS = dict(xy='error_mm',normal='normal_mm',along='along_mm',edge='edge_error_mm',time='time_error_ms',
              vin='vin_error_mps',vo_proxy='vout_proxy_error_mps',rms_px='reproj_rms_px',D='displacement_mm',
              Dn='normal_displacement_mm',delta='delta_error_mm',delta_timed='delta_vs_timed_mm',
              D_timed='displacement_vs_timed_mm',delta_normal='delta_abs_normal_mm',forecast='forecast_ms',
              B_forecast='b_forecast_ms')
SIGNED = ('normal','along','edge','time')
CI_FIELDS = ('xy','D','Dn','delta','delta_timed','D_timed','normal','edge','time')


def metric_rows(tag,data,zero_mm):
    result = dict(**tag,n=len(data),valid=int(data.valid.sum()),edge_valid=int(np.isfinite(data.dhat_mm).sum()),
                  paired_n=int(np.isfinite(data.delta_error_mm).sum()),
                  paired_timed_n=int(np.isfinite(data.delta_vs_timed_mm).sum()))
    result['failure_pct'] = 100*(1-result['valid']/len(data))
    for key,field in FIELDS.items():
        x = data[field].to_numpy(dtype=float)
        if key in SIGNED:
            v = x[np.isfinite(x)]
            result[key+'_bias'] = v.mean() if len(v) else np.nan
            result[key+'_median_signed'] = np.median(v) if len(v) else np.nan
            x = abs(x)
        result.update({key+'_'+k:v for k,v in stats(x).items()})
    x = data.signed_displacement_mm.to_numpy()
    result['signed_Dn_mean'] = x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan
    result['signed_Dn_median'] = np.nanmedian(x) if np.isfinite(x).any() else np.nan
    a,b = data.error_mm.to_numpy(),data.sync_mm.to_numpy()
    i = np.isfinite(a+b)
    result['xy_p95_diff'] = (np.quantile(a[i],.95)-np.quantile(b[i],.95)) if i.any() else np.nan
    bins = []
    for kind,d,dh,bin_id in [('swept','d_mm','dhat_mm','edge_bin'),('center','x_mm','xhat_mm','center_bin'),
                            ('center_as_edge','d_mm','xhat_mm','edge_bin')]:
        ref,pred,idx = data[d].to_numpy(),data[dh].to_numpy(),data[bin_id].to_numpy()
        for k,label in enumerate(['all',*BINS]):
            mask = np.ones(len(data),bool) if k==0 else idx==k-1
            cell = counts(ref[mask],pred[mask],zero_mm)
            bins.append(dict(**tag,target=kind,bin_mm=label,**cell))
            if k==0:
                result[kind+'_wrong'] = cell['wrong']
                result[kind+'_error_pct'] = cell['error_pct']
                result[kind+'_accuracy_pct'] = cell['accuracy_pct']
    missing = Counter(data.status.to_list())
    fails = dict(**tag,**{key:missing.get(key,0) for key in ('ok','missing','rank','no_root','past','horizon','depth','decoder')})
    assert sum(missing.values())==len(data) and not set(missing)-set(fails)
    return result,bins,fails


def ci_fields(data,boot,probs):
    fields = {}
    def interval(name,measure):
        lo,hi = bounds(measure,probs)
        fields[name+'_lo'],fields[name+'_hi'] = lo,hi
    for key in CI_FIELDS:
        x = data[FIELDS[key]].to_numpy()
        interval(key+'_median',boot.quantile(abs(x) if key in SIGNED else x))
    interval('delta_mean',boot.mean(data.delta_error_mm.to_numpy()))
    a,b = data.error_mm.to_numpy(),data.sync_mm.to_numpy()
    valid = np.isfinite(a+b)
    raw = boot.quantile(a,.95)
    interval('xy_p95',raw)
    if not valid.all():
        raw = boot.quantile(np.where(valid,a,np.nan),.95)
    interval('xy_p95_diff',raw-boot.quantile(np.where(valid,b,np.nan),.95))
    return fields


def save_csv(path,s):
    pd.DataFrame(s).to_csv(path,index=False,float_format='%.15g',na_rep='NA',lineterminator='\n',encoding='utf-8-sig')


def run(path,cfg,expected_n=None):
    root = Path(path)
    verify(root/'scored',parse(root/'scored.sha256.json'))
    links = parse(root/'scored/records.json')
    roots = cfg['independence']['roots']
    plan = cfg['planned_per_root']
    n = expected_n or len(roots)*plan['p1_sync_parents']
    out = root/'tables'
    out.mkdir()
    token = Key(roots[0],'test',cfg['panels']['test'],0,0)
    substream = cfg['study']['bootstrap_stream']
    boot = Bootstrap(n,plan['cluster_bootstrap'],token.rng(cfg,'resample',substream))
    dump(out/'bootstrap.json',dict(key=token.words(cfg,'resample')+[substream],n=n,
         repetitions=boot.repeats,unit='one fresh session / target',method='paired resample of pooled sessions',
         method_details='same resampled parents for all conditions; valid pairs selected after resampling',
         bounds=cfg['study']['percentiles'],quantile_method='linear'))
    results,per_seed,by_bin,fails = [],[],[],[]
    zero_mm = cfg['study']['event_zero_m']*1000
    expected_ids = None
    cache = {}
    for i,r in enumerate(links,1):
        data = pq.read_table(root/'scored'/(r['score']+'.parquet')).to_pandas()
        if expected_ids is None:
            expected_ids = data.parent_id.to_numpy()
        assert len(data)==n and np.array_equal(expected_ids,data.parent_id.to_numpy())
        rel = {k:v for k,v in r.items() if k not in ('input_id','job_id','sync_job','timed_job')}
        for who,frame in [('pooled',data),*data.groupby('root',sort=True)]:
            tag = dict(**rel,repeat=str(who))
            row,classes,failed = metric_rows(tag,frame,zero_mm)
            if who=='pooled':
                ck = (r['job_id'],r['sync_job'],r['timed_job'])
                if ck not in cache:
                    cache[ck] = ci_fields(frame,boot,cfg['study']['percentiles'])
                row.update(cache[ck])
                results.append(row)
            else:
                per_seed.append(row)
            by_bin.extend(classes)
            fails.append(failed)
        if i%30==0 or i==len(links):
            print('summary',i,'/',len(links),'unique interval sets',len(cache),flush=True)
    assert len(results)==len(links) and len(per_seed)==len(links)*len(roots)
    save_csv(out/'pooled.csv',results)
    save_csv(out/'per_seed.csv',per_seed)
    save_csv(out/'decisions.csv',by_bin)
    save_csv(out/'failure_counts.csv',fails)
    save_csv(out/'main_all.csv',[r for r in results if r['panel']=='main'])
    save_csv(out/'midterm.csv',[r for r in results if r['panel']=='main' and r['sigma_px']==1 and r['method']=='index'])
    dump(root/'tables.sha256.json',manifest(out))
    return dict(cells=len(results),per_seed=len(per_seed),decisions=len(by_bin),failure_rows=len(fails),
                distinct_intervals=len(cache))
