"""Machine-readable JSON contracts. Arrow fields are defined in io.py."""
from functools import lru_cache
from jsonschema import Draft202012Validator
import pyarrow as pa
from .io import FRAME,OBS,TRAJ,REF,UNITS,AXES,VERSION,CAL_ORDER

NUM = {'type':'number'}
STR = {'type':'string','minLength':1}
NN = {'type':'number','minimum':0}
POS = {'type':'number','exclusiveMinimum':0}
I64 = {'type':'string','pattern':r'^-?(0|[1-9][0-9]*)$'}


def seq(t,n=None):
    result = dict(type='array',items=t)
    if n is not None:
        result.update(minItems=n,maxItems=n)
    return result


def obj(**fields):
    return dict(type='object',properties=fields,required=list(fields),additionalProperties=False)


def arrow(spec):
    attrs = {}
    for f in spec:
        t = f.type
        if pa.types.is_list(t) or pa.types.is_fixed_size_list(t):
            typ = seq(NUM,t.list_size if pa.types.is_fixed_size_list(t) else None)
        else:
            typ = {pa.string():STR,pa.int64():I64,pa.float64():NUM,pa.bool_():{'type':'boolean'}}[t]
        if f.name in ('exposure_s','blur_px','heatmap_variance_px2'):
            typ = NN
        if f.name in ('visibility_proxy','confidence'):
            typ = dict(type='number',minimum=0,maximum=1)
        if f.name=='stamp':
            typ = dict(enum=['start','midpoint','end'])
        if f.name=='status':
            typ = dict(enum=['ok','dropped'])
        attrs[f.name] = dict(anyOf=[typ,dict(type='null')]) if f.nullable else typ
    return obj(**attrs)


def definitions():
    version = {'const':VERSION}
    vec = seq(NUM,3)
    vec2 = seq(NUM,2)
    mat = seq(vec,3)
    point = obj(camera_id=STR,K=mat,distortion=seq(NUM,5),distortion_order={'const':list(CAL_ORDER[-5:])},
                R_cw=mat,C_m=vec,size_px=seq({'type':'integer','minimum':1},2),
                covariance=seq(seq(NUM,15),15),covariance_order={'const':list(CAL_ORDER)},
                rotation_perturbation={'const':'left_camera'},valid_s=vec2,source=STR,
                crop_origin_px=vec2,resize_xy=seq(POS,2),clock_prior_mean_s=NUM,clock_prior_sd_s=NN)
    h = obj(schema_version=version,session_id=STR,rig_id=STR,court_id=STR,axes={'const':AXES},
            units={'const':UNITS},source={'enum':['real','analytic','ue']},time_origin=STR,reference_clock=STR,
            baseline_normal_xy=vec2,baseline_outer_m=NUM)
    event = obj(session_id=STR,rally_id=STR,parent_id=STR,contact_s=NUM,release_s=NUM,
                contact_center_m=vec,release_center_m=vec,v_in_mps=vec,v_out_mps=vec,
                w_in_radps=vec,w_out_radps=vec,baseline_x_m=NUM,edge_m=NUM,edge_at_s=NUM,
                decision={'enum':['IN','OUT']},reference={'const':'synthetic_swept_only'})
    defs = dict(session=h,calibration=seq(point),frames=arrow(FRAME),observations=arrow(OBS),
                references=arrow(REF),trajectory=arrow(TRAJ),truth_events=event)
    return {key:{'$schema':'https://json-schema.org/draft/2020-12/schema',
                 '$id':'urn:tennis:p1:v1:'+key,**val} for key,val in defs.items()}


@lru_cache
def validator(name):
    return Draft202012Validator(definitions()[name])


if __name__=='__main__':
    from ..config import ROOT
    from .io import dump
    for name,doc in definitions().items():
        Draft202012Validator.check_schema(doc)
        dump(ROOT/'schemas'/(name+'.schema.json'),doc)
