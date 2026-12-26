"""Only independent GATE parents. No test panel observations are generated here."""
from pathlib import Path
import csv
import time
import numpy as np

from src.physics.impact import Impact,Ball
from src.physics.flight import Incoming,Trajectory
from src.physics.footprint import swept_distance
from src.camera.exposure import integrate
from src.camera.projection import rig
from src.simulation.analytic import generate,export
from src.simulation.sample import matched
from src.config import suite,load
from src.adapters.readout import predict
from src.adapters.l0_frozen import fit_contacts
from src.contracts.io import dump,PublicBundle
from .design import camera_pair,public_readout,cells,clean_pixels
from .gradients import run as check_derivatives


def csvfile(path,rows):
    with Path(path).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ideal(cfg,keys):
    spec = public_readout(cfg)
    cameras = camera_pair(cfg)
    matrices = np.stack([c.P for c in cameras])
    rows = []
    levels = [x for x in cells(cfg) if x.panel=='main' and x.sigma_px==0]
    for seed in cfg['independence']['roots']:
        p = matched([k for k in keys if k.root==seed],cfg)
        arc = Incoming(p.q,p.v,p.tb,spec.ball)
        edge,_ = swept_distance(Impact(p.q,p.v,spec.ball),nodes=spec.nodes)
        for level in levels:
            uv,inside = clean_pixels(cameras,arc,level)
            t = level.times('known')
            result = predict(matrices,t,uv,spec)
            old = fit_contacts(matrices,t,uv,spec.ball.g,spec.ball.radius,spec.horizon)
            err = np.linalg.norm(result.q-p.q,axis=1)*1000
            row = dict(root=seed,fps=level.fps,delay_ms=1000*level.delay_s,n=len(p.q),
                       projected=int(inside.all(axis=(1,2)).sum()),valid=int(result.valid.sum()),
                       max_xy_mm=float(err.max()),max_edge_mm=float(np.max(abs(edge-result.edge))*1e3),
                       max_time_ms=float(np.max(abs(p.tb-result.tb))*1e3),
                       max_v_mps=float(np.linalg.norm(p.v-result.v,axis=-1).max()),
                       max_legacy_difference_mm=float(np.linalg.norm(old[0]-result.q,axis=-1).max()*1000))
            rows.append(row)
            tol = cfg['acceptance']['ideal_max_xy_mm_strictly_below']
            assert inside.all() and result.valid.all() and old[2].all(),row
            assert row['max_xy_mm']<tol and row['max_edge_mm']<tol and row['max_time_ms']<1e-5,row
            assert row['max_legacy_difference_mm']<1e-5 and row['max_v_mps']<1e-6,row
    return rows


def dense_reference(event,ticks):
    """No call to the support or ellipse routine. Evaluate the horizontal extrema by time scan."""
    b = event.ball
    vx,vy,vz = event.v
    vxout,vyout,vzout = event.vo
    s = ticks
    a = b.duration*((-vz)*s + (2*vz+vzout)*s**2 - (vz+vzout)*s**3)
    width = np.sqrt(np.maximum(0.,b.radius**2-(b.radius-a)**2))
    h = np.hypot(event.axis[0]*b.ellipse[0],event.axis[1]*b.ellipse[1])
    u = b.duration*s
    x = event.q[0]+u*vx+u*u*(vxout-vx)/(2*b.duration)
    return (x+4*s*(1-s)*b.shift*event.axis[0]-width*h).min()


def sensor_checks(cfg,keys):
    data = []
    coarse = np.linspace(0.,np.pi/2,cfg['study']['reference_substeps']+1)
    ticks = np.sin(coarse)**2
    ref = cfg['controls']['synthetic_reference']
    expected_packets = 2*(int(np.rint(np.ptp(ref['time_relative_to_observable_trigger_ms'])*ref['fps']/1000))+1)
    for j,k in enumerate(keys):
        bundle,ctx = generate(cfg,k)
        event = ctx['event']
        tr = ctx['trajectory']
        impact = tr.event
        assert len(bundle.frames)==expected_packets and len(bundle.observations)==expected_packets
        ref_distance = dense_reference(impact,ticks)
        tb = tr.tb
        tc = impact.ball.duration
        t0 = tb-.103
        p0,v0,w0 = tr.state(t0)
        rebuilt = Trajectory.from_launch(p0,v0,w0,impact.ball,t0,tb+.02,.065)
        cam = ctx['cameras'][j%2]
        # Independent single-factor shutter, occlusion and sampling probes for every parent.
        instant = integrate(cam,tr,tb,0.)
        true_px = cam.project(np.r_[impact.q,impact.ball.radius])[0]
        cross = integrate(cam,tr,tb+tc/2,2*tc,order=cfg['study']['exposure_quadrature'])
        t_dense = tb+tc/2+((np.arange(4096)+.5)/4096-.5)*2*tc
        dense_px = cam.project(tr.state(t_dense)[0])[0].mean(axis=0)
        hidden = integrate(cam,tr,tb,.001,blocks=[(tb-.002,tb+.002,0.)])
        assert hidden.status=='occluded' and hidden.centroid is None
        row = dict(root=k.root,parent=k.ids(cfg)['parent_id'],valid_frames=sum(r['valid'] for r in bundle.observations),
                   packets=len(bundle.frames),dense_edge_error_mm=abs(ref_distance-event['edge_m'])*1000,
                   launch_xy_mm=np.linalg.norm(rebuilt.event.q-impact.q)*1000,launch_time_ms=abs(rebuilt.tb-tb)*1000,
                   shutter_point_px=np.max(abs(instant.centroid-true_px)),shutter_quad_px=np.max(abs(cross.centroid-dense_px)))
        assert row['dense_edge_error_mm']<.001 and row['launch_xy_mm']<.1 and row['launch_time_ms']<.0001,row
        assert row['shutter_point_px']<1e-8 and row['shutter_quad_px']<1.e-4,row
        data.append(row)
        if (j+1)%128==0:
            print('G2 / G0   reference and sensor sessions',j+1,'/',len(keys),flush=True)
    return data


def drag_convergence(cfg,keys):
    """Validate the batch sampler at the actual P1-X kinematic range on gate inputs."""
    b = Ball.from_config(cfg)
    sample = matched(keys,cfg)
    times = np.array([-.11666666666667,-.10,-.055,-.001,.004,.016666666666667])
    ground = np.stack([Trajectory(t,Impact(p,v,b)).state(times)[0]
                       for t,p,v in zip(sample.tb,sample.q,sample.v)])
    vals = []
    for factor in [16,8,1]:
        h = cfg['study']['integrator_step_s']*factor
        trial = Incoming(sample.q,sample.v,sample.tb,b,step=h).positions(times)
        e = 1000*np.linalg.norm(trial-ground,axis=-1)
        vals.append(dict(step_ms=1000*h,n=len(sample.q),max_mm=float(e.max()),rmse_mm=float(np.mean(e*e)**.5)))
    assert vals[-1]['max_mm']<.001 and vals[-1]['rmse_mm']<vals[1]['rmse_mm']<vals[0]['rmse_mm'],vals
    return vals


def run(root,cfg):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    keys = suite(cfg,'gate')
    t0 = time.perf_counter()
    assert all(k.role=='gate' for k in keys)
    print('G3   scaled Jacobians',flush=True)
    results = check_derivatives(cfg)
    dump(root/'jacobians.json',results)
    print('G1   ideal gravity reconstruction and known clocks',flush=True)
    exact = ideal(cfg,keys)
    csvfile(root/'ideal.csv',exact)
    print('G2   RK4 convergence vs DOP853',flush=True)
    step = drag_convergence(cfg,keys)
    csvfile(root/'drag.csv',step)
    sensor = sensor_checks(cfg,keys)
    csvfile(root/'sensor.csv',sensor)
    print('G5   public/restricted contract',flush=True)
    public,ctx = export(root/'example',cfg,keys[0],names=('A','B','C','D'),
                        blocks={'B':[(-.012,.012,0.)],'C':[(.017,.025,.5)]},dropped={('D',2)})
    assert PublicBundle.read(root/'example/public')==public==PublicBundle.read(root/'example/public',True)
    maximum = lambda rows,key: float(max(abs(r[key]) for r in rows))
    summary = dict(accepted=True,role='gate',independent_parents=len(keys),
                   matched_cells=len(exact),matched_reads=sum(r['n'] for r in exact),
                   matched_valid=sum(r['valid'] for r in exact),
                   sync_xy_max_mm=maximum([r for r in exact if r['delay_ms']==0],'max_xy_mm'),
                   per_field_max={k:maximum(exact,k) for k in exact[0] if k.startswith('max_')},
                   contact_max_vs_dense_mm=maximum(sensor,'dense_edge_error_mm'),
                   contact_scan_intervals=cfg['study']['reference_substeps'],
                   drag_max_vs_dop853_mm=step[-1]['max_mm'],
                   launch_xy_max_mm=maximum(sensor,'launch_xy_mm'),launch_time_max_ms=maximum(sensor,'launch_time_ms'),
                   point_projection_max_px=maximum(sensor,'shutter_point_px'),shutter_max_vs_dense_px=maximum(sensor,'shutter_quad_px'),
                   sensor_frames=sum(r['packets'] for r in sensor),sensor_valid=sum(r['valid_frames'] for r in sensor),
                   derivative_blocks=len(results),derivative_checks=sum(len(r['records']) for r in results),
                   derivative_worst_best_ratio=max(min(t['ratio'] for t in r['records']) for r in results),
                   duration_s=time.perf_counter()-t0)
    dump(root/'sanity.json',summary)
    print(summary,flush=True)
    return summary


if __name__=='__main__':
    # Development check only. This never produces an experiment authorization.
    from datetime import datetime
    run(Path('.work')/('precheck_'+datetime.now().strftime('%H%M%S_%f')),load())
