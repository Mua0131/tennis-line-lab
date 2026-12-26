"""Adapter for measured or UE detections. No assumed constant framerate or simulated noise."""
from ..contracts.io import PublicBundle, session_record, FK, OPTIONAL
from ..camera.clock import pts_midpoint


def frame(sid,camera_id,frame_id,pts,epoch,timebase,exposure_s,stamp='midpoint',image_uri=None,
          status='ok',row_delay_s=0.,row_reference_px=0.):
    t = pts_midpoint(pts,epoch,timebase,exposure_s,stamp)
    return dict(session_id=sid,camera_id=camera_id,frame_id=int(frame_id),pts=int(pts),epoch=int(epoch),
                timebase_num=int(timebase[0]),timebase_den=int(timebase[1]),stamp=stamp,nominal_mid_s=t,
                exposure_s=exposure_s,row_delay_s=row_delay_s,row_reference_px=row_reference_px,
                status=status,image_uri=image_uri)


def detection(f,rally_id,trajectory_id,track_id,detector_id,uv=None,reason=None,**features):
    allowed = set(OPTIONAL[3:])|{'reliability_source'}
    if not set(features)<=allowed:
        raise ValueError('Unknown detector features')
    r = {k:f[k] for k in FK}
    r.update(dict(rally_id=rally_id,trajectory_id=trajectory_id,track_id=track_id,detector_id=detector_id,
                  valid=uv is not None,reason=reason,u_px=None if uv is None else uv[0],
                  v_px=None if uv is None else uv[1],reliability_source='none'))
    r.update({k:None for k in OPTIONAL[3:]})
    r.update(features)
    return r


def ingest(sid,calibration,frames,observations,source='real',anchor='A'):
    if source not in ('real','ue'):
        raise ValueError('Use the analytic simulator for synthetic inputs')
    return PublicBundle(session_record(sid,source,anchor),calibration,frames,observations).validate()
