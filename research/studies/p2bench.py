"""One cold process per method. Warm latency measures a full one-rally call without detector I/O."""
import time
T0=time.perf_counter()
import sys,platform
from pathlib import Path
import psutil
import numpy as np
import numba
from .records import frozen,selected,fitted,Public,put,write_rows,SEEDS
from src.joint.engine import estimate


def latency(run,method):
    numba.set_num_threads(1)
    cfg=frozen(run)
    r=run/'phase2'
    target=r/'benchmark'
    solver=selected(cfg,method)
    rows=[];full=[]
    for seed in SEEDS:
        model=fitted(cfg,seed)
        p=Public.read(r/'records/C_window_warm'/str(seed)/'public/observations.npz')
        first=p.subset(slice(0,1))
        t=time.perf_counter()
        estimate(first,solver,model)
        if seed==SEEDS[0]:
            cold=dict(first_call_s=time.perf_counter()-t,process_warmup_s=time.perf_counter()-T0)
        probes=[p.subset(slice(i,i+1)) for i in range(min(len(p.session),192))]
        for k in range(3):
            for j,a in enumerate(probes):
                t=time.perf_counter_ns()
                out=estimate(a,solver,model)
                dt=(time.perf_counter_ns()-t)/1.e6
                rows.append(dict(method=method,root=seed,session=int(a.session[0]),repeat=k,full_ms=dt,
                    init_ms=out.timing['init_s']*1000,solve_ms=out.timing['refine_s']*1000,
                    code=out.code[0],cap_stop=int(out.stats[0,9]==1)))
                full.append(dt)
    peak=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)
    write_rows(target/(method+'.csv'),rows)
    put(target/(method+'.json'),dict(method=method,n_calls=len(rows),unique_sessions=len({r['session'] for r in rows}),
             peak_bytes=peak,p50_ms=float(np.median(full)),p95_ms=float(np.quantile(full,.95)),
             p95_init_ms=float(np.quantile([r['init_ms'] for r in rows],.95)),
             p95_solve_ms=float(np.quantile([r['solve_ms'] for r in rows],.95)),cap_fraction=np.mean([r['cap_stop'] for r in rows]),
             timeout_policy='iteration cap, no wall censoring',timeout_fraction=0.,threads=1,window_after_trigger_ms=100.,**cold))


if __name__=='__main__':latency(Path(sys.argv[1]),sys.argv[2])
