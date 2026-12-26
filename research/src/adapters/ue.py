"""Private, renderer-only exchange. Never load these files in an estimator."""
import numpy as np
from scipy.spatial.transform import Rotation
from ..contracts.io import VERSION

S = np.diag([1.,-1.,1.])
B = np.array([[0.,0.,1.],[1.,0.,0.],[0.,-1.,0.]])


def ue_camera(cam):
    world_to_local = B@cam.R@S.T
    return dict(camera_id=cam.name,center_cm=100*(S@cam.C),
                actor_quat_xyzw=Rotation.from_matrix(world_to_local.T).as_quat(),
                K_px=cam.K,size_px=cam.wh,brown_k1_k2_p1_p2_k3=cam.dist,
                pixel_center='0,0',need_offaxis=bool(np.any(cam.fpp[2:]!=np.asarray(cam.wh)/2)))


def ue_project_pinhole(meta, xyz_cm):
    """Separate camera convention check, no Brown distortion."""
    rot = Rotation.from_quat(meta['actor_quat_xyzw']).as_matrix()
    local = (np.asarray(xyz_cm)-meta['center_cm'])@rot
    if np.any(local[...,0] <= 0):
        raise ValueError('Behind camera')
    ideal = np.stack([local[...,1],-local[...,2],local[...,0]],axis=-1)@np.asarray(meta['K_px']).T
    return ideal[...,:2]/ideal[...,2:]


def trajectory_rows(trajectory, ident, cfg):
    t0,t1 = trajectory.tb,trajectory.te
    parameters = cfg['study']
    def ticks(a,b,dt):
        return np.linspace(a,b,int(np.ceil((b-a)/dt))+1)
    times = np.r_[ticks(trajectory.start,t0,parameters['flight_export_dt_s'])[:-1],
                  ticks(t0,t1,parameters['contact_export_dt_s']),
                  ticks(t1,trajectory.stop,parameters['flight_export_dt_s'])[1:]]
    p,v,w = trajectory.state(times)
    rot = Rotation.identity()
    rows = []
    for j,t in enumerate(times):
        if j:
            rot = Rotation.from_rotvec(.5*(w[j]+w[j-1])*(t-times[j-1]))*rot
        branch = 'incoming' if t<t0 else 'outgoing' if t>t1 else 'contact'
        q,L = None,None
        if branch=='contact':
            q,L = trajectory.event.ellipse_at(np.clip((t-t0)/(t1-t0),0.,1.))
            q,L = q.tolist(),L.ravel().tolist()
        rows.append(dict(trajectory_id=ident,time_s=float(t),p_m=p[j].tolist(),v_mps=v[j].tolist(),
                         omega_radps=w[j].tolist(),quat_xyzw=rot.as_quat().tolist(),branch=branch,
                         patch_center_m=q,L_rowmajor_m=L))
    return rows


def render_manifest(cameras,frames,rows,court,ball,blocks):
    poses = []
    for r in rows:
        rot = Rotation.from_quat(r['quat_xyzw']).as_matrix()
        poses.append(dict(time_s=r['time_s'],p_cm=100*S@r['p_m'],v_cmps=100*S@r['v_mps'],
                          omega_radps=-S@r['omega_radps'],branch=r['branch'],
                          actor_quat_xyzw=Rotation.from_matrix(S@rot@S.T).as_quat(),
                          patch_center_xy_cm=None if r['patch_center_m'] is None else 100*S[:2,:2]@r['patch_center_m'],
                          patch_L_cm=None if r['L_rowmajor_m'] is None else
                          100*S[:2,:2]@np.array(r['L_rowmajor_m']).reshape(2,2)))
    paint = {name:[100*x0,-100*y1,100*x1,-100*y0] for name,(x0,y0,x1,y1) in court.geometry()['paint_m'].items()}
    return dict(schema_version=VERSION,access='renderer_only',axes='UE left-handed X forward Y right Z up',
                units='cm,s,rad',geometry=dict(paint_cm=paint,net_x_cm=-50*court.length_m,radius_cm=100*ball.radius),
                camera_poses=[ue_camera(c) for c in cameras],samples=poses,frames=frames,visibility_blocks_s=blocks,
                interpolation='cubic Hermite with velocities; SLERP attitude; respect event knots',
                instructions=['disable second bounce simulation','apply lens distortion once',
                              'integrate shutter subframes once; disable engine blur if externally averaged',
                              'return detector outputs and nominal packets only'])
