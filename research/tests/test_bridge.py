from copy import deepcopy
import pytest
import numpy as np
from src.adapters.real import detection,ingest,frame
from src.camera.projection import rig
from src.contracts.io import calibration_record,PublicBundle
from src.bridge import pack
from src.acquisition.panel import draws,SEEDS
from scripts.export_ue_batch import shot,put,schedule
from scripts.check_ue import check


def fake(cfg,kind='real'):
    cams=rig(cfg,('A','B'),False)
    cal=[calibration_record(c,np.eye(15)*1.e-9,source='fixture') for c in cams]
    cal[1]['clock_prior_mean_s']=.00012
    frames=[];obs=[]
    for a in cams:
        for k in range(25):
            f=frame('dry',a.name,k,k-12,0,(1,120),.0003,status='dropped' if k==7 else 'ok')
            frames.append(f)
            if k!=7:
                obs.append(detection(f,'r','z','ball','net',uv=(1.,2.),blur_dx=1.,blur_dy=0.,blur_px=.65,
                                     visibility_proxy=.9,confidence=.92))
    return ingest('dry',cal,frames,obs,source=kind)


@pytest.mark.parametrize('kind',['ue','real'])
def test_bridge(tmp_path,cfg,kind):
    z=fake(cfg,kind)
    z.write(tmp_path/'public')
    a=pack(PublicBundle.read(tmp_path/'public'),6,'raw')
    b=pack(PublicBundle.read(tmp_path/'public',True),6,'raw')
    for k,x in a.arrays().items():np.testing.assert_array_equal(x,b.arrays()[k])
    assert a.valid.sum()==48 and not a.valid[0,:,7].any()
    assert a.warm[0,1].mean()==pytest.approx(.00012)
    with pytest.raises(ValueError,match='Duplicate'):pack(z,8,'corrected')
    z.calibration[1]['clock_prior_mean_s']=0.
    assert pack(z,8,'corrected').warm.max()==0.
    z.frames[1].update(pts=-12,nominal_mid_s=-.1)
    with pytest.raises(ValueError,match='jump'):pack(z,8,'raw')


@pytest.mark.parametrize('detail',['field','association','shutter','slot','truth'])
def test_bad_bundle(cfg,detail):
    z=fake(cfg)
    if detail=='field':z.observations[5]['confidence']=None
    if detail=='association':z.observations[-1]['track_id']='other'
    if detail=='shutter':z.frames[6]['row_delay_s']=.1
    if detail=='slot':z.frames.pop(7)
    if detail=='truth':z.observations[0]['true_time']=0
    with pytest.raises(ValueError):pack(z,9,'raw')


def test_exchange_ue(tmp_path):
    f=tmp_path/'render.json'
    put(f,shot(draws(4,'gate',491,SEEDS[2],1),63,'check'))
    out=check(f)
    assert out['frames']==50 and out['max_px']<1.e-7
    v=np.arange(1.,65.);v/=v.sum()
    a=schedule(v,2000)
    assert a.sum()==2000 and abs(a-v*2000).max()<1.
