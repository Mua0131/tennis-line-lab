"""Phase 1 batch exchange. No labels, RNG keys, regimes or hidden schedules in solver inputs."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import numpy as np

from src.physics.flight import Incoming
from src.physics.impact import Ball,Impact
from src.physics.footprint import swept_distance
from src.simulation.sample import matched
from src.contracts.io import dump
from .design import public_readout,camera_pair,cells,clean_pixels,noisy_pixels
from .storage import token,table,vector_array,manifest


def zcols(v,prefix):
    return {prefix+axis:v[:,j] for j,axis in enumerate('xyz')}


def build(root,cfg,keys):
    """One truth table, one unique file per distinct observation tensor, a blinded request list."""
    path = Path(root)
    private,public = path/'private',path/'input'
    private.mkdir()
    (public/'pixels').mkdir(parents=True)
    # Freeze identities before first trajectory or detector variate is sampled.
    split = [dict(**k.ids(cfg),**asdict(k)) for k in keys]
    if len({r['session_id'] for r in split})!=len(keys):
        raise ValueError('Each primary unit must be an independent session')
    dump(private/'split.json',split)
    p = matched(keys,cfg)
    readout = public_readout(cfg)
    cameras = camera_pair(cfg)
    event = Impact(p.q,p.v,readout.ball)
    dmin,smin = swept_distance(event,nodes=readout.nodes)
    release = event.state(1.)[0]
    table(private/'events.parquet',dict(parent_id=p.ids,root=[k.root for k in keys],x_m=p.q[:,0],y_m=p.q[:,1],
            contact_s=p.tb,release_s=p.tb+event.ball.duration,release_x_m=release[:,0],release_y_m=release[:,1],
            edge_m=dmin,edge_time_s=p.tb+smin*event.ball.duration,**zcols(p.v,'v_'),**zcols(event.vo,'vo_')),
            'private first center, pre/post velocities m/s, swept support at target baseline; same contact for P1-X')
    dump(private/'model.json',dict(phase='P1',normal=[1,0],intercept_m=0.,regimes={
        'gravity':asdict(readout.ball),'drag':asdict(Ball.from_config(cfg))},
        source_keys='split.json',rng='SeedSequence PCG64',sensor='instantaneous pinhole, Gaussian per coordinate',
        axis_order='[parent,camera A/B,frame oldest to newest,pixel u/v]',units=['m','s','px']))
    # The fixed decoder gets no per-event reference parameters.
    dump(public/'rig.json',dict(matrices=[cam.P.tolist() for cam in cameras],
                                sizes=[cam.wh for cam in cameras],readout=asdict(readout)))
    jobs,links,samples = {},[],{}
    rows = list(cells(cfg))
    gravity = Incoming(p.q,p.v,p.tb,readout.ball)
    drag = Incoming(p.q,p.v,p.tb,Ball.from_config(cfg),step=cfg['study']['integrator_step_s'])
    for level in rows:
        branch = drag if level.panel=='drag' else gravity
        actual,visible = clean_pixels(cameras,branch,level)
        uv = noisy_pixels(cameras,actual,visible,level,p.noise,cfg['study']['noise_tick_hz'])
        key = hashlib.sha256(np.ascontiguousarray(uv,dtype='<f8').tobytes()).hexdigest()[:28]
        if not (public/'pixels'/f'{key}.parquet').exists():
            table(public/'pixels'/f'{key}.parquet',dict(parent_id=p.ids,uv=vector_array(uv)),
                  'public float64 C order [parent,2 cameras,F,2 coordinates] in px; NaN=outside image')
        samples[level.cell_id] = key
        for how in cfg['study']['methods']:
            # T holds the actual exposure AND the noisy tensor exactly equal to the synchronous input.
            sample = samples[level.ref_id] if how=='tag' else key
            item = dict(pixels=sample,times_s=level.times(how).tolist())
            job = token(item)
            jobs[job] = item
            stamp = 'sync' if how=='tag' else 'physical'
            times = level.times(stamp)
            links.append(dict(**asdict(level),cell_id=level.cell_id,ref_cell=level.ref_id,method=how,job_id=job,
                         sample_id=sample,actual_B_s=times[1].tolist(),actual_last_s=float(times.max()),
                         assumed_B_s=float(level.times(how)[1,-1]),span_ms=1000*(level.nframes-1)/level.fps,
                         actual_last_B_s=float(times[1,-1])))
    # Avoid revealing the order of the benchmark variants to the estimator.
    dump(public/'requests.json',jobs)
    dump(private/'links.json',links)
    check_links(links,jobs)
    dump(path/'input.sha256.json',manifest(public))
    dump(path/'private.sha256.json',manifest(private))
    return dict(parents=len(keys),conditions=len(rows),method_cells=len(links),
                unique_fits=len(jobs),unique_inputs=len(set(samples.values())))


def check_links(links,jobs):
    by_pair = {(r['cell_id'],r['method']):r for r in links}
    assert len(by_pair)==len(links)
    for link in links:
        k = link['cell_id']
        tag = by_pair[k,'tag']
        ref = by_pair[link['ref_cell'],'index']
        assert tag['sample_id']==ref['sample_id']
        assert tag['actual_B_s']==ref['actual_B_s']
        assert by_pair[k,'index']['sample_id']==by_pair[k,'known']['sample_id']
        assert abs(by_pair[k,'index']['actual_last_B_s']-link['delay_s'])<1e-15
        req = jobs[link['job_id']]
        assert req['pixels']==link['sample_id']
        offset = link['delay_s'] if link['method']!='known' else 0.
        assert np.allclose(np.asarray(link['actual_B_s'])-req['times_s'][1],offset,atol=1e-14,rtol=0.)
        if link['slot']==0:
            assert link['job_id']==ref['job_id']
