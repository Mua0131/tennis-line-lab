import json
import numpy as np
import pytest
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from src.config import suite
from src.adapters.real import detection,frame,ingest
from src.adapters.ue import S,B,ue_camera,ue_project_pinhole
from src.camera.projection import rig
from src.contracts.io import PublicBundle,calibration_record,read_table,write_table,REF
from src.simulation.analytic import export,generate


def test_identity_disjoint(cfg):
    a,b = suite(cfg,'gate'),suite(cfg,'test')
    assert len(b)==6000 and len(a)==768
    ids = [k.ids(cfg) for k in a+b]
    for kind in ids[0]:
        assert len({r[kind] for r in ids})==len(a+b)
    states = {tuple(k.words(cfg,stream)) for k in a+b for stream in cfg['independence']['streams']}
    assert len(states)==(len(a)+len(b))*len(cfg['independence']['streams'])
    with pytest.raises(ValueError):
        suite(cfg,'cal')


def test_ue_basis_and_axes(cfg):
    xyz = np.random.default_rng(7).uniform([-.3,-2.,.02],[.3,2.,1.],(50,3))
    for cam in rig(cfg,('A','B','C','D'),False):
        meta = ue_camera(cam)
        act = Rotation.from_quat(meta['actor_quat_xyzw']).as_matrix()
        assert abs(np.linalg.det(act)-1)<1.e-12
        assert np.max(abs(B.T@act.T@S-cam.R))<1e-12
        assert np.max(abs(ue_project_pinhole(meta,100*xyz@S.T)-cam.project(xyz)[0]))<1e-9
        assert np.max(abs(S@meta['center_cm']*.01-cam.C))<1e-12
    a,b = xyz[:2]
    assert np.allclose(np.cross(S@a,S@b),-S@np.cross(a,b))


def test_multiview_export(tmp_path,cfg,key):
    out = tmp_path/'case'
    bundle,private = export(out,cfg,key,names=('A','B','C','D'),blocks={'B':[(-1.,1.,0.)]},dropped={('C',10)})
    assert len(bundle.frames)==100 and len(bundle.observations)==99
    for jsonl in [False,True]:
        x = PublicBundle.read(out/'public',use_jsonl=jsonl)
        assert x==bundle
    assert all(not r['valid'] and r['u_px'] is None for r in bundle.observations if r['camera_id']=='B')
    assert not any(r['camera_id']=='C' and r['frame_id']==10 for r in bundle.observations)
    manifest = json.loads((out/'renderer_only/ue.json').read_text(encoding='utf8'))
    actual = pq.read_table(out/'private/trajectory.parquet').to_pylist()
    assert len(actual)==len(manifest['samples'])
    tr = private['trajectory']
    t = [r['time_s'] for r in actual]
    assert tr.tb in t and tr.te in t and np.all(np.diff(t)>0)
    assert len(manifest['frames'])==99
    assert all(abs(sum(f['weights'])-1.)<1e-12 for f in manifest['frames'])
    for r,pose in zip(actual,manifest['samples']):
        assert np.allclose(S@pose['p_cm']*.01,r['p_m'])
        assert np.allclose(-S@pose['omega_radps'],r['omega_radps'])
        assert r['branch']==pose['branch']
    assert all('truth' not in f.name for f in (out/'public').iterdir())


def test_hidden_visibility_and_pairing(cfg,key):
    base,p = generate(cfg,key)
    changed,q = generate(cfg,key,blocks={'B':[(-.01,.01,0.)]},dropped={('B',0)})
    assert base.calibration==changed.calibration
    assert p['event']==q['event']
    assert [r for r in base.observations if r['camera_id']=='A']==[r for r in changed.observations if r['camera_id']=='A']
    assert base.observations[-1]==changed.observations[-1]
    assert not any(x.get('reason')=='occluded' for x in changed.observations)
    assert not any(k in vars(base) for k in ['event','clocks','key','detector','actual'])


def real_case(cfg):
    cam = rig(cfg)[0]
    cal = calibration_record(cam,np.eye(15)*1e-9,source='lab')
    origin = 1_900_000_000_000_000_000
    f = frame('trial','A',4,origin+7,origin,(1,10**9),.0001,image_uri='images/a4.png')
    a = detection(f,'r1','t1','x','real_detector',[18.,32.],confidence=.5)
    b = detection(f,'r1','t1','y','real_detector',[21.,42.])
    return ingest('trial',[cal],[f],[a,b])


def test_real_packet_and_ue_return(cfg,tmp_path):
    x = real_case(cfg)
    x.write(tmp_path/'raw')
    assert PublicBundle.read(tmp_path/'raw',True)==x
    assert str(x.frames[0]['pts']) in (tmp_path/'raw/frames.jsonl').read_text()
    assert x.frames[0]['nominal_mid_s']==7e-9
    assert ingest('trial',x.calibration,x.frames,x.observations,source='ue').observations==x.observations
    ref = dict(session_id='trial',rally_id='r1',trajectory_id='t1',source='high_speed',annotator='r2',
               reference_uri='side/4.png',scale_m_per_px=.0003,edge_low_m=-.001,edge_high_m=.001,
               t_low_s=None,t_high_s=None,ambiguity='spans_boundary')
    write_table(tmp_path/'ref.parquet',[ref],REF)
    assert read_table(tmp_path/'ref.parquet',REF)==[ref]


@pytest.mark.parametrize('location,field',[('session','seed'),('calibration','true_clock'),('observations','ground_truth'),
                                          ('frames','contact_phase'),('observations','true_visibility')])
def test_reject_oracles(cfg,location,field):
    x = real_case(cfg)
    dest = getattr(x,location)
    (dest[0] if isinstance(dest,list) else dest)[field] = 1
    with pytest.raises(ValueError):
        x.validate()


@pytest.mark.parametrize('patch',[{'cov_uu':1.,'cov_uv':2.,'cov_vv':1.},{'valid':False},{'u_px':np.nan},
                                  {'frame_id':55},{'v_px':None},{'confidence':1.02}])
def test_reject_invalid(cfg,patch):
    x = real_case(cfg)
    x.observations[0].update(patch)
    with pytest.raises(ValueError):
        x.validate()


def test_reject_duplicate_or_unknown_frames(cfg):
    x = real_case(cfg)
    x.frames.append(x.frames[0].copy())
    with pytest.raises(ValueError):
        x.validate()
    x = real_case(cfg)
    x.frames[0]['image_uri'] = '../private/truth.json'
    with pytest.raises(ValueError):
        x.validate()
    x = real_case(cfg)
    x.frames[0]['pts'] += 1000
    with pytest.raises(ValueError):
        x.validate()
