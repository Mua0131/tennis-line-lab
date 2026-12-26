"""Cross-check numerical renderer handoff. Does not represent UE or hardware validation."""
from pathlib import Path
import numpy as np
import json,sys
from scipy.spatial.transform import Rotation
from scripts.export_ue_batch import manifest,generate,parse,digest,put,read_rows,write_rows
from studies.ledger import receipt


def check(file):
    s=parse(file)
    assert s['access']=='renderer_only'
    times=np.array([p['t_s'] for p in s['samples']])
    assert np.all(np.diff(times)>0.)
    assert s['first_s'] in times and s['release_s'] in times
    centers={p['t_s']:p['center_cm'] for p in s['samples']}
    assert abs(centers[s['first_s']][2]-3.35)<1.e-8 and abs(centers[s['release_s']][2]-3.35)<1.e-8
    intr={z['camera_id']:z for z in s['camera_poses']}
    assert len(s['frames'])==50 and len(intr)==2
    err=[];used=0
    for frame in s['frames']:
        cam=intr[frame['camera_id']]
        knots=frame['render_subsamples_s_weight']
        t,w=np.array(knots).T
        assert abs(w.sum()-1.)<1.e-9
        assert abs(t@w-frame['physical_mid_s'])<1.e-12
        assert np.max(abs(t-frame['physical_mid_s']))<=frame['exposure_s']*.5
        # Independently reproject saved UE positions through lens and exposure.
        rot=Rotation.from_quat(cam['actor_quat_xyzw']).as_matrix()
        points=np.array([centers[j] for j in t])
        local=(points-cam['center_cm'])@rot
        assert np.all(local[:,0]>.1)
        x=local[:,1]/local[:,0];y=-local[:,2]/local[:,0]
        k1,k2,p1,p2,k3=cam['brown_k1_k2_p1_p2_k3']
        r=x*x+y*y;mag=1+k1*r+k2*r*r+k3*r**3
        u=mag*x+2*p1*x*y+p2*(r+2*x*x)
        v=mag*y+2*p2*x*y+p1*(r+2*y*y)
        uv=(np.stack([u,v,np.ones_like(v)],1)@np.array(cam['K_px']).T)[:,:2]
        keep=((uv>=-.5)&(uv<[1919.5,1079.5])).all(1)
        estimate=np.average(uv[keep],weights=w[keep],axis=0) if keep.any() else np.zeros(2)
        err.append(np.linalg.norm(estimate-frame['expected_analytic_centroid_px']))
        used+=int(keep.any())
    if max(err)>1.e-7:raise ValueError((file,max(err)))
    return dict(name=file.name,frames=len(err),in_view=used,max_px=max(err),pinhole_px=s['max_undistorted_projection_difference_px'])


def write(run):
    folder=run/'handoff'
    folder.mkdir(exist_ok=False,parents=True)
    file=folder/'ue_hard_sample_manifest.json'
    d=manifest(run,file)
    pilot=folder/'ue_pilot'
    idx=generate(d,pilot,'Pilot',64,1)
    assert len(set(y['cell'] for y in idx))==64
    verify=[]
    for y in idx:
        f=pilot/y['file']
        assert digest(f)==y['sha256']
        verify.append(check(f))
    write_rows(folder/'ue_roundtrip.csv',verify)
    assert sum(int(a['targeted_count_2000']) for a in d['cells'])==2000
    assert abs(sum(a['targeted'] for a in d['cells'])-1)<1.e-12
    result=dict(cases=len(verify),frames=sum(x['frames'] for x in verify),
       in_view=sum(x['in_view'] for x in verify),max_px=max(x['max_px'] for x in verify),
       pinhole_max_px=max(x['pinhole_px'] for x in verify),engine_launched=False,
       physical_camera=False,exporter_sha=digest(Path(__file__).parent/'export_ue_batch.py'))
    receipt(folder,'ue_verified.json',result)
    print(result)


if __name__=='__main__':write(Path(sys.argv[1]))
