"""Inference subprocess. Its only command arguments are blinded input and output locations."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from src.adapters.readout import Readout,predict
from src.physics.impact import Ball
from src.contracts.io import dump
from .storage import parse,table,vector_array,unpack,token


def run(inputs,outputs):
    public,results = Path(inputs),Path(outputs)
    rig = parse(public/'rig.json')
    if set(rig)!={'matrices','sizes','readout'}:
        raise ValueError('Unexpected rig metadata')
    spec = rig['readout']
    ball = Ball(**spec.pop('ball'))
    l0 = Readout(ball,**spec)
    matrices = np.asarray(rig['matrices'])
    jobs = parse(public/'requests.json')
    results.mkdir()
    (results/'residuals').mkdir()
    runtime = []
    for i,(job,req) in enumerate(jobs.items(),1):
        if set(req)!={'times_s','pixels'} or token(req)!=job:
            raise ValueError('Unexpected request')
        times = np.asarray(req['times_s'])
        f = public/'pixels'/(req['pixels']+'.parquet')
        start = perf_counter()
        obs = pq.read_table(f)
        if obs.column_names!=['parent_id','uv']:
            raise ValueError('Non-observable field in input')
        n = len(obs)
        uv = unpack(obs['uv'],(n,*times.shape,2))
        tic = perf_counter()
        pred = predict(matrices,times,uv,l0)
        dt = perf_counter()-tic
        # One versioned prediction tensor and one residual tensor per distinct input/clock.
        table(results/(job+'.parquet'),dict(parent_id=obs['parent_id'],x_m=pred.q[:,0],y_m=pred.q[:,1],
              contact_s=pred.tb,v_x=pred.v[:,0],v_y=pred.v[:,1],v_z=pred.v[:,2],vo_x=pred.vo_proxy[:,0],
              vo_y=pred.vo_proxy[:,1],vo_z=pred.vo_proxy[:,2],edge_m=pred.edge,valid=pred.valid,status=pred.status,
              reproj_rms_px=np.sqrt(np.mean(np.sum(pred.residual**2,axis=3),axis=(1,2)))),
              'predicted first center, inferred velocity m/s, frozen rebound and footprint proxy')
        table(results/'residuals'/(job+'.parquet'),dict(parent_id=obs['parent_id'],
              residual_xy_px=vector_array(pred.residual.astype(np.float32),kind=pa.float32())),
              'float32 predicted-minus-observed residual, same tensor layout as input')
        runtime.append(dict(job_id=job,n=n,measurements=int(np.isfinite(uv).all(axis=-1).sum()),
                            valid=int(pred.valid.sum()),solver_s=dt,read_fit_write_s=perf_counter()-start))
        if i%20==0 or i==len(jobs):
            print('L0',i,'/',len(jobs),flush=True)
    dump(results/'runtime.json',runtime)
    return len(jobs)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('public',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.public,args.output)
