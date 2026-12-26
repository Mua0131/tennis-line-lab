"""Analytic sensor producer with an explicit public / restricted / renderer-only split."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ..adapters.ue import trajectory_rows, render_manifest
from ..adapters.real import frame
from ..physics.court import Court
from ..physics.flight import Trajectory
from ..physics.footprint import swept_distance, call
from ..camera.clock import Clock
from ..camera.projection import rig, cal_covariance
from ..camera.exposure import integrate,shutter_nodes
from ..contracts.io import PublicBundle,session_record,calibration_record,FK,TRAJ,dump,write_table,VERSION
from .detector import Detector
from .sample import sensor_parent


def generate(cfg, key, names=('A','B'), blocks=None, dropped=(), overrides=None):
    """Each override only changes one particular camera's clock. Times are seconds."""
    blocks = {} if blocks is None else blocks
    overrides = {} if overrides is None else overrides
    ids = key.ids(cfg)
    sid = ids['session_id']
    impact,tb,requested = sensor_parent(key,cfg)
    tr = Trajectory(tb,impact)
    cams = rig(cfg,names)
    ref = cfg['controls']['synthetic_reference']
    order = cfg['study']['exposure_quadrature']
    fps = ref['fps']
    limits = np.asarray(ref['time_relative_to_observable_trigger_ms'])*fps*.001
    trigger = np.arange(np.ceil(limits[0]),np.floor(limits[1])+1)/fps
    detector = Detector.from_config(cfg)
    cal,fr,obs,actual,states,subframes,clock_truth = [],[],[],[],[],[],{}
    for cam in cams:
        i = ord(cam.name)-ord('A')
        crng, trng = key.rng(cfg,'camera',i), key.rng(cfg,'timing',i)
        cov = cal_covariance(cam,cfg)
        delta = crng.normal(size=15)*np.sqrt(np.diag(cov))
        calibrated = cam.perturb(delta)
        phase = 0. if i==0 else trng.uniform(*ref['physical_phase_B_frames_uniform'])/fps
        error = 0. if i==0 else trng.uniform(*ref['residual_B_frames_uniform'])/fps
        clock = overrides.get(cam.name,Clock(phase,error,jitter_sd_s=ref['clock_jitter_sd_ms']*.001))
        exposure = trng.uniform(*ref['exposure_ms_uniform'])*.001
        nominal, real = clock.times(trigger,trng)
        prior_sd = 0. if i==0 else np.ptp(ref['residual_B_frames_uniform'])/fps/np.sqrt(12)
        cal.append(calibration_record(calibrated,cov,prior_sd))
        signed = asdict(clock)
        if not np.isfinite(signed['jump_after_s']):
            signed['jump_after_s'] = None
        clock_truth[cam.name] = dict(**signed,calibration_delta=delta.tolist(),exposure_s=exposure)
        z = key.rng(cfg,'detector',1,i).normal(size=(len(trigger),5))
        u = key.rng(cfg,'missing',i).random(len(trigger))
        barriers = blocks.get(cam.name,())
        for j,(nom,t) in enumerate(zip(nominal,real)):
            lost = (cam.name,j) in dropped
            pkt = frame(sid,cam.name,j,round(nom*1.e9),0,(1,10**9),exposure,
                        row_delay_s=clock.row_delay_s,row_reference_px=clock.row_reference,
                        status='dropped' if lost else 'ok')
            fr.append(pkt)
            mid = clock.effective_row_time(float(t),tr,cam)
            meta = dict(camera_id=cam.name,frame_id=j,true_exposure_mid_s=mid,trigger_s=trigger[j],
                        nominal_mid_s=pkt['nominal_mid_s'],exposure_s=exposure)
            if lost:
                actual.append(dict(**meta,status='dropped'))
                continue
            exp = integrate(cam,tr,mid,exposure,barriers,order)
            detection,diag = detector.observe(exp,z[j],u[j],cam.wh)
            reason = detection['reason']
            if not detection['valid']:
                # Public missingness does not reveal whether the ground-truth ball was hidden.
                detection['reason'] = 'not_detected'
            obs.append(dict(**{k:pkt[k] for k in FK},rally_id=ids['rally_id'],trajectory_id=ids['parent_id'],
                            track_id='ball_1',detector_id='synthetic_centroid_v1',**detection))
            actual.append(dict(**meta,status='visible' if reason is None else reason,**diag))
            ts,mass,trans = shutter_nodes(mid,exposure,[tr.tb,tr.te],barriers,order)
            subframes.append(dict(**meta,node_times_s=ts,weights=mass,transmission=trans))
        states.append(dict(camera_id=cam.name,K=cam.K.tolist(),R_cw=cam.R.tolist(),C_m=cam.C.tolist(),
                           size_px=cam.wh,distortion=cam.dist.tolist()))
    d,s = swept_distance(impact,nodes=cfg['study']['support_nodes'])
    if abs(float(d)-requested)>1e-11:
        raise RuntimeError('Wrong requested edge')
    event = dict(**ids,contact_s=tr.tb,release_s=tr.te,contact_center_m=impact.state(0.)[0].tolist(),
                 release_center_m=impact.state(1.)[0].tolist(),v_in_mps=impact.v.tolist(),v_out_mps=impact.vo.tolist(),
                 w_in_radps=impact.omega.tolist(),w_out_radps=impact.wo.tolist(),baseline_x_m=0.,edge_m=float(d),
                 edge_at_s=tr.tb+float(s)*impact.ball.duration,decision=str(call(d)),reference='synthetic_swept_only')
    bundle = PublicBundle(session_record(sid,'analytic'),cal,fr,obs).validate()
    return bundle,dict(event=event,actual=actual,subframes=subframes,clocks=clock_truth,states=states,
                       cameras=cams,trajectory=tr,blocks=blocks,detector=asdict(detector),key=asdict(key))


def export(path,cfg,key,**options):
    out = Path(path)
    bundle,context = generate(cfg,key,**options)
    bundle.write(out/'public')
    private = out/'private'
    private.mkdir()
    tr = context['trajectory']
    rows = trajectory_rows(tr,context['event']['parent_id'],cfg)
    write_table(private/'trajectory.parquet',rows,TRAJ)
    table = pa.Table.from_pylist([context['event']]).replace_schema_metadata(
        {'access':'private','version':VERSION,'table':'truth_events','units':'SI'})
    pq.write_table(table,private/'truth_events.parquet',compression='zstd')
    info = {k:context[k] for k in ['event','clocks','states','actual','blocks','detector','key']}
    dump(private/'truth.json',dict(**info,ball=asdict(tr.event.ball),version=VERSION,court=Court.from_config(cfg).geometry(),
         trajectory_model='DOP853 + finite Hermite contact',rtol=tr.rtol,atol=tr.rtol*.02,
         interpolation='piecewise cubic Hermite for position; respect touch and release; SLERP orientation'))
    dump(out/'renderer_only/ue.json',render_manifest(context['cameras'],context['subframes'],rows,
                                                    Court.from_config(cfg),tr.event.ball,context['blocks']))
    return bundle,context
