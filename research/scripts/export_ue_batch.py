"""Batch recipe for clean-room renderer-only UE data. Does not launch Unreal or alter an existing project."""
from pathlib import Path
import argparse,csv,json,sys,hashlib
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.acquisition.panel import SEEDS,draws,panel,augmented,rig,CAMERAS,CATEGORIES
from src.acquisition.render import dense,point,GN,GW,NT
from src.joint.camera import pin
from src.adapters.ue import ue_camera,ue_project_pinhole,S
from studies.p4design import SEEDS,REF,HARD,BITS,LABELS
from studies.ledger import digest,parse,read_rows,put,write_rows,convert

ARMS=('Random','Stratified','Targeted','Hard','Pilot')
NAMESPACE=78241

def schedule(q,n):
    raw=q*n
    c=np.floor(raw).astype(int)
    c[np.argsort(-(raw-c),kind='stable')[:n-c.sum()]]+=1
    assert c.sum()==n
    return c


def camera(c,i):
    a=SimpleNamespace(name='ABCD'[i],R=c[:9].reshape(3,3),C=c[9:12],fpp=c[12:16],
        K=np.array([[c[12],0.,c[14]],[0.,c[13],c[15]],[0.,0.,1.]]),dist=c[16:21],wh=(1920,1080))
    return ue_camera(a)


def manifest(run,target):
    path=run/'phase4/mining'
    q=parse(path/'probabilities.json')
    p=np.mean([q[str(s)] for s in SEEDS],axis=0)
    source=read_rows(path/'cells.csv')
    quotas=schedule(p,2000)
    rows=[]
    for j,mask in enumerate(BITS):
        cells=[r for r in source if int(r['h'])==j]
        rows.append(dict(cell=LABELS[j],bits=list(map(int,mask)),reference=REF[j],hard=HARD[j],targeted=p[j],
            targeted_count_2000=quotas[j],targeted_roots=[q[str(s)][j] for s in SEEDS],
            mine_samples=sum(int(r['n']) for r in cells),mine_fail_or_wrong=sum(int(r['failed']) for r in cells)))
    obj=dict(schema_version='tennis-ue-1.0',access='renderer_only',source_run=run.name,
        status='numerical_recipe_only_no_engine_capture',source_sha256=digest(path/'probabilities.json'),
        mining_seeds=list(SEEDS),targeted_estimator='mean of 3 independently mined proposals; each 25% reference + 75% risk-weighted',
        bit_order=list(CATEGORIES),mixture_2000=quotas@BITS/2000,expected_probabilities=p@BITS,
        units=dict(world='m',ue='cm',time='s',deviation='frames',intrinsics='px',angles='deg'),
        render=dict(camera_count=2,fps=120,indices=[-12,12],size=[1920,1080],sample_at='physical_exposure_center',
                    subframes='5 point Gauss-Legendre per interval split at contact and lift-off',
                    lens='Brown k1 k2 p1 p2 k3 applied once',distortion=[-.05,.01,.0002,-.0001,0.],
                    K=[[1200.,0.,960.],[0.,1200.,540.],[0.,0.,1.]],pixel_center=[0,0],global_shutter=True,
                    target_m=[-1.,0.,.7],camera_A_m=[6.,-6.,4.],camera_B_m=[[6.,6.,4.],[6.,-5.,4.]],
                    axes='X outward, Y along baseline, Z up. UE cm = 100 * [X,-Y,Z].',
                    baseline_x_m=0.,origin='midpoint of outside edge',baseline_extends_into_court=True,
                    radius_cm=3.35,label='minimum inner swept edge, d<=0 is IN',
                    processing='integrate subframes in linear light, no second motion blur or physics; no baked-in synthetic detector noise'),
        marginal_rules=dict(under5={'0':'uniform over four bins, uniform within 5-20/20-50/50-100/100-150 mm',
                                    '1':'uniform 0-5 mm', 'side':'independent +/- with equal probability'},
                     fast={'0':[15,30],'1':[30,45],'unit':'m/s'},
                     long={'0':[.125,.5],'1':[1,2],'unit':'ms'},offset={'0':[0,.16],'1':[.5,1.],
                         'unit':'frames','sign':'symmetric, true minus warm-corrected label, independent of shutter phase'},
                     gap={'0':[0,0],'1':[16,64],'unit':'ms','view':'B only, centered on first contact'},
                     narrow={'0':12.,'1':1.,'unit':'m separation'}),
        independent=dict(incidence_deg=[10,25],azimuth_deg=[-20,20],along_m=[-3,3],impact_time_ms=[-20,20],
               camera_B_phase_frames=[-.5,.5],frame_jitter_sd_ms=.05,cd=.507,mass_kg=.0577,
               contact_ms=4.,restitution=.75,friction=.35,omega_rad_s=[0.,0.,0.]),
        trial_design=dict(pilot_one_per_cell=64,random=2000,stratified=2000,targeted=2000,hard_holdout=2000,
                          note='Proposed UE schedule, no measured render outcomes.',generator_namespace=NAMESPACE),
        cells=rows)
    put(target,obj)
    return obj


def shutter(center,width,first,last):
    lo,hi=center-width/2,center+width/2
    knots=[lo]+[t for t in [first,last] if lo<t<hi]+[hi]
    sample=[]
    for a,b in zip(knots[:-1],knots[1:]):
        for x,w in zip(GN,GW):sample.append([float((a+b)/2+(b-a)*x/2),float(.5*w*(b-a)/width)])
    assert abs(sum(a[1] for a in sample)-1.)<1.e-10
    return sample


def shot(d,cell,tag):
    p,h=panel(d,**augmented(d,BITS[[cell]]))
    x=h.g[0]
    t0=float(x[2]);t1=t0+float(x[9])
    c=h.camera[0];K=[camera(q,j) for j,q in enumerate(c)]
    b=np.zeros((2,NT,6));dense(x,b)
    def pt(t):return np.array(point(b,x,t))
    # Include every subframe as an exact rendered position, not just an interpolated frame center.
    frames=[];ct=[]
    gap=augmented(d,BITS[[cell]])['gap1'][0]
    for j in range(2):
        for k in range(25):
            mid=h.t[0,j,k];dt=p.width[0,j]
            sub=shutter(mid,dt,t0,t1)
            ct.extend(a[0] for a in sub)
            frames.append(dict(camera_id='AB'[j],frame_id=k,nominal_mid_s=p.time[0,j,k],
                       nominal_pts_ns=int(round(p.time[0,j,k]*1.e9)),warm_correction_s=p.warm[0,j].mean(),
                       exposure_s=dt,physical_mid_s=mid,render_subsamples_s_weight=sub,
                       center_cm=100*S@pt(mid),expected_analytic_centroid_px=h.uv[0,j,k],
                       apply_B_gap=bool(j==1 and abs(mid-t0)<.0005*gap)))
    times=np.unique(np.r_[np.linspace(-.11,.11,111),np.linspace(t0,t1,33),t0,t1,ct])
    pos=np.stack([pt(t) for t in times])
    cm=100*pos@S
    samples=[]
    for t,y,xyz in zip(times,pos,cm):
        v=.5e6*(pt(t+1.e-6)-pt(t-1.e-6))
        scale=1.
        if t0<t<t1:scale=y[2]/.0335
        samples.append(dict(t_s=t,center_cm=xyz,velocity_cm_s=100*S@v,visual_z_scale=scale,
                    branch='flight_in' if t<t0 else 'flight_out' if t>t1 else 'contact'))
    err=0.
    for z,a in zip(K,c):
        rectified=ue_project_pinhole(z,cm)
        ideal=a.copy();ideal[16:]=0.
        truth=np.array([pin(ideal,*y)[:2] for y in pos])
        err=max(err,float(np.max(np.abs(rectified-truth))))
    if err>1.e-7:raise ValueError('UE coordinates')
    return dict(schema_version='tennis-ue-shot-1.0',session=tag,access='renderer_only',stratum=LABELS[cell],
        camera_poses=K,frames=frames,samples=samples,center_epoch_s=.25,
        instructions='Add +0.25 s for sequence time. Use exact samples at shutter nodes. Do not integrate twice.',
        first_s=t0,release_s=t1,gap_camera_B_ms=gap,reference_edge_mm=1000.*x[15],
        visual_model='center and vertical compression proxy only, not a material simulation or contact truth',
        simulation_input=dict(speed_mps=x[19],v_in_mps=x[3:6],v_out_mps=x[6:9],first_xy_m=x[:2]),
        max_undistorted_projection_difference_px=err)


def generate(doc,dest,arm,count,run_id=0):
    if arm not in ARMS or count<1 or count>100000 or not 0<=run_id<1000:raise ValueError()
    target=np.array([x['targeted'] for x in doc['cells']])
    probs={'Targeted':target,'Random':REF,'Stratified':np.ones(64)/64,'Pilot':np.ones(64)/64,'Hard':HARD}
    assert len(target)==64 and abs(target.sum()-1.)<1.e-12
    a=ARMS.index(arm);sid=NAMESPACE+5*run_id+a
    gen=np.random.default_rng([NAMESPACE,run_id,a,8])
    numbers=schedule(probs[arm],count)
    if arm in ('Random','Hard'):ids=gen.choice(64,size=count,p=probs[arm])
    else:ids=gen.permutation(np.repeat(np.arange(64),numbers))
    dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    for j,c in enumerate(ids):
        # Fresh panel namespace, independent stream and explicit UE identifier. No evaluation ID.
        d=draws(4,'gate',sid,SEEDS[0],1,start=j)
        label=f'UE{run_id:03d}_{arm}_{j:05d}'
        s=shot(d,int(c),label)
        file=dest/(label+'.json')
        file.write_text(json.dumps(s,ensure_ascii=False,allow_nan=False,default=convert),encoding='utf8')
        rows.append(dict(session=label,cell=LABELS[c],file=file.name,sha256=digest(file),
                  frames=len(s['frames']),samples=len(s['samples']),projection_error_px=s['max_undistorted_projection_difference_px']))
    write_rows(dest/'index.csv',rows)
    print('UE renderer-only',arm,'shots',len(rows),'maximum pinhole error',max(x['projection_error_px'] for x in rows),flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'docs/ue_hard_sample_manifest.json')
    p.add_argument('--arm',choices=ARMS,default='Pilot')
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--run-id',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    generate(parse(opts.manifest),opts.out,opts.arm,opts.count,opts.run_id)
