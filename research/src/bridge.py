"""Private-free packing of one local candidate from the public Phase 1 acquisition contract.

The learned priors in the published simulation cannot be certified on a real rig.
This adapter packs data only; pass/fail flags below are ingestion checks, not claims
that an out-of-distribution detector or timestamp-jump classifier was validated.
"""
from pathlib import Path
import argparse,numpy as np
from .contracts.io import PublicBundle,decode_camera
from .acquisition.public import Public,FEATURES


def pack(bundle,uid,clock_state):
    if type(bundle)!=PublicBundle:raise TypeError('PublicBundle only')
    z=bundle.validate();s=z.session
    if not isinstance(uid,int) or uid<0 or uid>=10**13:raise ValueError('Set a unique nonstudy integer id below 10^13')
    if clock_state not in ('raw','corrected'):raise ValueError('Specify time correction status')
    if not np.allclose(s['baseline_normal_xy'],[1.,0.]):raise ValueError('Transform into baseline coordinates first')
    reference=s['reference_clock']
    cals={u['camera_id']:u for u in z.calibration}
    names=[reference]+sorted(set(cals)-{reference})
    m=len(names)
    if not 2<=m<=4:raise ValueError('2, 3 or 4 cameras only')
    dims=(1,m,25)
    cam=np.zeros((1,m,21));pixels=np.zeros((*dims,2));valid=np.zeros(dims,bool)
    times=np.zeros(dims);warm=np.zeros((1,m,24));feat=np.zeros((*dims,5));width=np.zeros((1,m))
    tracks={(y['rally_id'],y['trajectory_id'],y['track_id'],y['detector_id']) for y in z.observations}
    if len(tracks)!=1:raise ValueError('Provide one associated target and a single detector per request')
    hits={(u['camera_id'],u['frame_id']):u for u in z.observations}
    if len(hits)!=len(z.observations):raise ValueError('ambiguous association')
    for j,name in enumerate(names):
        entry=cals[name];a=decode_camera(entry)
        cam[0,j]=np.r_[a.R.ravel(),a.C,a.fpp,a.dist]
        w=entry['clock_prior_mean_s']
        if (j==0 or clock_state=='corrected') and abs(w)>1.e-12:
            raise ValueError('Duplicate correction or reference clock not anchored')
        # The compact kernel consumes the mean only. It cannot reconstruct pulse scatter.
        warm[0,j,:]=w
        frames=sorted([f for f in z.frames if f['camera_id']==name],key=lambda r:r['frame_id'])
        if len(frames)!=25 or np.any(np.diff([f['frame_id'] for f in frames])!=1):
            raise ValueError('Expected 25 consecutive frame slots, including dropped packets')
        shutter=[f['exposure_s'] for f in frames]
        if np.ptp(shutter)>1.e-11 or any(f['row_delay_s']!=0 for f in frames):
            raise ValueError('Split scene or use a rolling/variable shutter estimator')
        width[0,j]=shutter[0]
        times[0,j]=[f['nominal_mid_s'] for f in frames]
        if np.any(abs(120.*np.diff(times[0,j])-1.)>.5):
            raise ValueError('Non-120 fps or suspect jump in exposure timestamps; review the window')
        for k,f in enumerate(frames):
            row=hits.get((name,f['frame_id']))
            if not row or not row['valid']:continue
            vector=[row[key] for key in ('blur_dx','blur_dy','blur_px','visibility_proxy','confidence')]
            if any(v is None for v in vector):raise ValueError('Missing measurable features; do not impute from truth')
            pixels[0,j,k]=row['u_px'],row['v_px']
            feat[0,j,k]=vector;valid[0,j,k]=True
    return Public(np.array([uid],dtype=np.int64),cam,pixels,times,width,valid,feat,warm,np.array([s['baseline_outer_m']]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--uid',required=True,type=int)
    parser.add_argument('--clock',choices=('raw','corrected'),required=True)
    parser.add_argument('--jsonl',action='store_true')
    args=parser.parse_args()
    p=pack(PublicBundle.read(args.folder,args.jsonl),args.uid,args.clock)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    if args.out.suffix!='.npz':raise ValueError('Use an npz output')
    with args.out.open('xb') as fh:np.savez(fh,**p.arrays())
    print('Public fields packed for research only; validate on independent real calibration before decisions.')
