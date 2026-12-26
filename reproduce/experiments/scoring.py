"""Only the scorer joins predictions to references. Parent order and denominators are checked."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.contracts.io import dump
from src.eval.metrics import bucket
from .storage import parse,table,manifest,verify


def join_check(pred,truth):
    if not np.array_equal(pred.parent_id.to_numpy(),truth.parent_id.to_numpy()):
        raise ValueError('Mismatched parent order or records')
    assert np.array_equal(np.isfinite(pred.x_m),pred.valid)
    assert np.array_equal(np.isfinite(pred.edge_m),pred.status.eq('ok'))


def delta(a,b,columns,units=1.):
    return (a[columns].to_numpy()-b[columns].to_numpy())*units


def norm(x):
    return np.sqrt(np.sum(x*x,axis=1))


def basic(pred,truth):
    join_check(pred,truth)
    xy = delta(pred,truth,['x_m','y_m'],1000)
    return dict(error_mm=norm(xy),normal_mm=xy[:,0],along_mm=xy[:,1],
                edge_error_mm=(pred.edge_m-truth.edge_m).to_numpy()*1000,
                time_error_ms=(pred.contact_s-truth.contact_s).to_numpy()*1000,
                vin_error_mps=norm(delta(pred,truth,['v_x','v_y','v_z'])),
                vout_proxy_error_mps=norm(delta(pred,truth,['vo_x','vo_y','vo_z'])),
                reproj_rms_px=pred.reproj_rms_px.to_numpy())


def run(path):
    root = Path(path)
    verify(root/'predictions',parse(root/'predictions.sha256.json'))
    verify(root/'private',parse(root/'private.sha256.json'))
    links = parse(root/'private/links.json')
    lookup = {(r['cell_id'],r['method']):r for r in links}
    refs = pq.read_table(root/'private/events.parquet').to_pandas()
    if refs.parent_id.duplicated().any():
        raise ValueError('Duplicated target')
    path = root/'scored'
    path.mkdir()
    records = []
    for r in links:
        job = r['job_id']
        refjob = lookup[r['ref_cell'],'index']['job_id']
        known_job = lookup[r['cell_id'],'known']['job_id']
        matched_job = refjob if r['method']=='tag' else known_job
        def get(j):
            return pq.read_table(root/'predictions'/(j+'.parquet')).to_pandas()
        pred,sync,matched = get(job),get(refjob),get(matched_job)
        values = basic(pred,refs)
        sync_err = basic(sync,refs)['error_mm']
        match_err = basic(matched,refs)['error_mm']
        displacement = delta(pred,sync,['x_m','y_m'],1000)
        signed = r['actual_last_B_s']-r['assumed_B_s']
        direct = norm(delta(pred,matched,['x_m','y_m'],1000))
        n = len(refs)
        cell = r['cell_id']+'_'+r['method']
        table(path/(cell+'.parquet'),dict(parent_id=refs.parent_id,root=refs.root,valid=pred.valid,
              status=pred.status,**values,sync_mm=sync_err,timed_mm=match_err,
              displacement_mm=norm(displacement),normal_displacement_mm=abs(displacement[:,0]),
              signed_displacement_mm=displacement[:,0],delta_error_mm=values['error_mm']-sync_err,
              displacement_vs_timed_mm=direct,delta_vs_timed_mm=values['error_mm']-match_err,
              delta_abs_normal_mm=abs(values['normal_mm'])-abs(1000*(sync.x_m-refs.x_m).to_numpy()),
              clock_error_ms=np.full(n,1000*signed),forecast_ms=(refs.contact_s-r['actual_last_s'])*1000,
              b_forecast_ms=(refs.contact_s-r['actual_last_B_s'])*1000,
              d_mm=refs.edge_m*1000,dhat_mm=pred.edge_m*1000,x_mm=refs.x_m*1000,xhat_mm=pred.x_m*1000,
              edge_bin=bucket(refs.edge_m*1000),center_bin=bucket(refs.x_m*1000)),
              'paired events; forecast uses latest physical exposure, sign positive outside')
        records.append(dict(panel=r['panel'],fps=r['fps'],sigma_px=r['sigma_px'],slot=r['slot'],
                frames_B=round(r['fps']*r['delay_s'],12),delay_ms=1000*r['delay_s'],method=r['method'],
                frames_per_camera=r['nframes'],span_ms=r['span_ms'],clock_error_ms=1000*signed,score=cell,
                input_id=r['sample_id'],job_id=job,sync_job=refjob,timed_job=matched_job))
    dump(path/'records.json',records)
    dump(root/'scored.sha256.json',manifest(path))
    return dict(records=len(records),parent_rows=len(refs),rows=len(records)*len(refs))
