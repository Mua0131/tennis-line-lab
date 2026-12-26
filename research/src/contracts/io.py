"""Stable, typed public records with a positive list for each metadata object."""
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..camera.projection import Camera, CAL_ORDER
from ..camera.clock import pts_midpoint

VERSION = 'tennis.phase1.v1'
UNITS = dict(position='m',velocity='m/s',angle='rad',time='s',pixels='px')
AXES = 'W:baseline_outer_midpoint,+x_out,+z_up,right; camera:right,down,forward; pixel_center:0,0'
S, I, F, B = pa.string(), pa.int64(), pa.float64(), pa.bool_()


def schema(name, fields, nullable=(), access='public'):
    return pa.schema([pa.field(k, v, nullable=k in nullable) for k,v in fields.items()],
                     metadata={'version':VERSION,'table':name,'units':json.dumps(UNITS),
                               'axes':AXES,'access':access})


FK = dict(session_id=S,camera_id=S,frame_id=I)
FRAME = schema('frames',dict(**FK,pts=I,epoch=I,timebase_num=I,timebase_den=I,stamp=S,
               nominal_mid_s=F,exposure_s=F,row_delay_s=F,row_reference_px=F,status=S,image_uri=S),
               nullable=('image_uri',))
OPTIONAL = ['reason','u_px','v_px','cov_uu','cov_uv','cov_vv','blur_dx','blur_dy','blur_px',
            'visibility_proxy','confidence','heatmap_kurtosis','heatmap_variance_px2']
OBS = schema('observations',dict(**FK,rally_id=S,trajectory_id=S,track_id=S,detector_id=S,valid=B,
             reliability_source=S,reason=S,**{k:F for k in OPTIONAL[1:]}),nullable=OPTIONAL)
REF = schema('references',dict(session_id=S,rally_id=S,trajectory_id=S,source=S,annotator=S,reference_uri=S,
             scale_m_per_px=F,edge_low_m=F,edge_high_m=F,t_low_s=F,t_high_s=F,ambiguity=S),
             nullable=('scale_m_per_px','edge_low_m','edge_high_m','t_low_s','t_high_s','ambiguity'),
             access='restricted')
TRAJ = schema('trajectory',dict(trajectory_id=S,time_s=F,p_m=pa.list_(F,3),v_mps=pa.list_(F,3),
              omega_radps=pa.list_(F,3),quat_xyzw=pa.list_(F,4),branch=S,patch_center_m=pa.list_(F),
              L_rowmajor_m=pa.list_(F)),nullable=('patch_center_m','L_rowmajor_m'),access='private')
ALL = {'frames':FRAME,'observations':OBS,'references':REF,'trajectory':TRAJ}


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    def convert(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False,
                               default=convert)+'\n',encoding='utf-8')


def load(path):
    return Path(path).read_text(encoding='utf-8')


def write_table(path, rows, spec):
    for row in rows:
        _keys(row,spec.names)
        for f in spec:
            if not f.nullable and row[f.name] is None:
                raise ValueError(f'Missing {f.name}')
    table = pa.Table.from_pylist(rows, schema=spec)
    table.validate(full=True)
    pq.write_table(table,path,compression='zstd')


def read_table(path,spec):
    t = pq.read_table(path)
    if not t.schema.equals(spec,check_metadata=False) or t.schema.metadata!=spec.metadata:
        raise ValueError(f'Wrong columns, units, types or permissions: {path}')
    return t.to_pylist()


def _keys(obj,allowed):
    if set(obj) != set(allowed):
        raise ValueError(f'Unexpected or missing fields: {sorted(set(obj)^set(allowed))}')


def _finite(obj):
    if isinstance(obj,dict):
        for v in obj.values():
            _finite(v)
    elif isinstance(obj,(tuple,list)):
        for v in obj:
            _finite(v)
    elif isinstance(obj,(float,np.floating,np.ndarray)) and not np.isfinite(obj).all():
        raise ValueError('Nonfinite input')


def session_record(sid,source,anchor='A'):
    return dict(schema_version=VERSION,session_id=sid,rig_id='rig_01',court_id='court_01',axes=AXES,
                units=UNITS.copy(),source=source,time_origin='local_trigger',reference_clock=anchor,
                baseline_normal_xy=[1.,0.],baseline_outer_m=0.)


def calibration_record(cam,cov,offset_sd_s=0.,source='synthetic_estimate',valid=(-1.,1.)):
    return dict(camera_id=cam.name,K=cam.K.tolist(),distortion=cam.dist.tolist(),distortion_order=list(CAL_ORDER[-5:]),
                R_cw=cam.R.tolist(),C_m=cam.C.tolist(),size_px=list(cam.wh),covariance=np.asarray(cov).tolist(),
                covariance_order=list(CAL_ORDER),rotation_perturbation='left_camera',valid_s=list(valid),source=source,
                crop_origin_px=[0,0],resize_xy=[1.,1.],clock_prior_mean_s=0.,clock_prior_sd_s=offset_sd_s)


def decode_camera(c):
    k = np.asarray(c['K'])
    cam = Camera(c['camera_id'],tuple(c['size_px']),[k[0,0],k[1,1],k[0,2],k[1,2]],c['R_cw'],c['C_m'],c['distortion'])
    if not np.array_equal(cam.K,k):
        raise ValueError('Noncanonical intrinsics')
    return cam


@dataclass
class PublicBundle:
    session: dict
    calibration: list
    frames: list
    observations: list

    def validate(self):
        from .spec import validator
        s = self.session
        _keys(s,session_record('', 'analytic'))
        validator('session').validate(s)
        for obj in [s,self.calibration,self.frames,self.observations]:
            _finite(obj)
        if s['schema_version']!=VERSION or s['axes']!=AXES or s['units']!=UNITS or s['source'] not in ('analytic','ue','real'):
            raise ValueError('Bad acquisition metadata')
        if abs(np.linalg.norm(s['baseline_normal_xy'])-1)>1e-10:
            raise ValueError('Invalid baseline')
        cameras = {}
        for c in self.calibration:
            _keys(c,'camera_id K distortion distortion_order R_cw C_m size_px covariance covariance_order '
                  'rotation_perturbation valid_s source crop_origin_px resize_xy clock_prior_mean_s clock_prior_sd_s'.split())
            if not isinstance(c['source'],str):
                raise ValueError('Camera source must be a string')
            cam = decode_camera(c)
            cov = np.asarray(c['covariance'])
            if (cam.name in cameras or c['covariance_order']!=list(CAL_ORDER) or c['distortion_order']!=list(CAL_ORDER[-5:])
                or c['rotation_perturbation']!='left_camera' or cov.shape!=(15,15) or not np.allclose(cov,cov.T)
                or np.linalg.eigvalsh(cov).min() < -1e-12 or c['clock_prior_sd_s']<0 or min(c['resize_xy'])<=0):
                raise ValueError('Bad camera or calibration covariance')
            cameras[cam.name] = c
        if s['reference_clock'] not in cameras:
            raise ValueError('Missing reference clock')
        fk = lambda r: tuple(r[k] for k in FK)
        records = {}
        for f in self.frames:
            _keys(f,FRAME.names)
            key = fk(f)
            if key in records or key[0]!=s['session_id'] or key[1] not in cameras:
                raise ValueError('Bad frame key')
            if f['status'] not in ('ok','dropped') or (f['status']=='dropped' and f['image_uri'] is not None):
                raise ValueError('Bad frame status')
            if f['image_uri'] is not None:
                uri = f['image_uri'].replace('\\','/')
                if uri.startswith('/') or ':' in uri or '..' in uri.split('/'):
                    raise ValueError('Image URI must be a relative path')
            t = pts_midpoint(f['pts'],f['epoch'],[f['timebase_num'],f['timebase_den']],f['exposure_s'],f['stamp'])
            a,b = cameras[key[1]]['valid_s']
            if abs(t-f['nominal_mid_s'])>1e-11 or not a<=t<=b:
                raise ValueError('Inconsistent or uncalibrated timestamp')
            records[key] = f
        seen = set()
        for r in self.observations:
            _keys(r,OBS.names)
            key = fk(r)
            tag = key + (r['track_id'],r['detector_id'])
            if key not in records or records[key]['status']!='ok' or tag in seen:
                raise ValueError('Duplicate detection or missing frame')
            seen.add(tag)
            if not r['valid']:
                if not r['reason'] or any(r[k] is not None for k in OPTIONAL[1:]):
                    raise ValueError('Missing observation must use nulls and a reason')
                continue
            uv = np.asarray([r['u_px'],r['v_px']],float)
            if r['reason'] is not None or not np.isfinite(uv).all() or np.any(uv<-.5) or np.any(uv>=np.array(cameras[key[1]]['size_px'])-.5):
                raise ValueError('Invalid measurement')
            x,y,z = r['cov_uu'],r['cov_uv'],r['cov_vv']
            if (x,y,z)!=(None,None,None) and (None in (x,y,z) or min(x,z)<=0 or x*z<=y*y):
                raise ValueError('Invalid pixel covariance')
            a,b,l = r['blur_dx'],r['blur_dy'],r['blur_px']
            if (a,b,l)!=(None,None,None) and (None in (a,b,l) or abs(a*a+b*b-1)>1e-5 or l<0):
                raise ValueError('Invalid blur vector')
            for k in ('visibility_proxy','confidence'):
                if r[k] is not None and not 0<=r[k]<=1:
                    raise ValueError('Invalid reliability')
        return self

    def write(self, path):
        from .spec import validator
        self.validate()
        validator('calibration').validate(self.calibration)
        path = Path(path)
        path.mkdir(exist_ok=False,parents=True)
        dump(path/'session.json',self.session)
        dump(path/'calibration.json',self.calibration)
        for name,spec in [('frames',FRAME),('observations',OBS)]:
            data = getattr(self,name)
            write_table(path/(name+'.parquet'), data,spec)
            with (path/(name+'.jsonl')).open('w',encoding='utf-8') as f:
                for row in data:
                    mapped = {k:str(v) if spec.field(k).type == I else v for k,v in row.items()}
                    validator(name).validate(mapped)
                    f.write(json.dumps(mapped,allow_nan=False,ensure_ascii=False)+'\n')

    @classmethod
    def read(cls, path, use_jsonl=False):
        from .spec import validator
        path = Path(path)
        def data(name,spec):
            if not use_jsonl:
                return read_table(path/(name+'.parquet'),spec)
            rows = []
            for line in load(path/(name+'.jsonl')).splitlines():
                obj = json.loads(line)
                _keys(obj,spec.names)
                validator(name).validate(obj)
                rows.append({k:int(v) if spec.field(k).type==I else v for k,v in obj.items()})
            return rows
        cal = json.loads(load(path/'calibration.json'))
        validator('calibration').validate(cal)
        return cls(json.loads(load(path/'session.json')),cal,
                   data('frames',FRAME),data('observations',OBS)).validate()
