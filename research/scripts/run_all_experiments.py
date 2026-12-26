"""TennisLab full reproduction on a new run id. No dependence on previous scored trajectories."""
import argparse,datetime as dt,os,sys,subprocess,re,shutil,time,importlib.util,sysconfig
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def environment(threads):
    if not __debug__:raise RuntimeError('Assertions required. Remove -O.')
    if not 1<=threads<=128:raise ValueError('Invalid thread count')
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    work=ROOT/'.work'
    values={'PYTHONPATH':str(ROOT),'PYTHONUTF8':'1','PYTHONOPTIMIZE':'0','PYTHONDONTWRITEBYTECODE':'1',
            'NUMBA_THREADING_LAYER':'workqueue','NUMBA_NUM_THREADS':str(threads),
            'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTHONPYCACHEPREFIX':str(work/'pycache')}
    for k in ['NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
              'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:values[k]='1'
    for key,name in [('TMP','temp'),('TEMP','temp'),('TMPDIR','temp'),('MPLCONFIGDIR','mpl'),
                     ('NUMBA_CACHE_DIR','numba'),('XDG_CACHE_HOME','cache')]:
        f=work/name;f.mkdir(parents=True,exist_ok=True);values[key]=str(f)
    # Resolve the installed local runtime if present; no downloads and no account interaction.
    shared=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies'
    for node in [ROOT/'scripts/node_modules',shared/'node/node_modules']:
        if (node/'playwright').is_dir():
            values['NODE_PATH']=os.pathsep.join([str(node),os.getenv('NODE_PATH','')])
            break
    if (shared/'python/python.exe').is_file() and not os.getenv('PDF_PYTHON'):
        values['PDF_PYTHON']=str(shared/'python/python.exe')
    os.environ.update(values)
    sys.dont_write_bytecode=True


def call(*args):
    print('>',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-B','-u',*map(str,args)],cwd=ROOT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default='rep_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--threads',type=int,default=min(os.cpu_count() or 1,12))
    p.add_argument('--resume',action='store_true',help='Continue a completed block only after verifying its inputs.')
    p.add_argument('--skip-phase1',action='store_true',help='Use the accepted Phase 1 summary for historical context.')
    p.add_argument('--verify-only',action='store_true',help='Read-only check of a completed run.')
    p.add_argument('--until',choices=['phase1','phase2','phase3','phase4','all'],default='all')
    a=p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,32}',a.run_id):p.error('Unsafe run id')
    environment(a.threads)
    rid=a.run_id
    run=Path('runs')/rid
    if a.verify_only:
        call('-m','scripts.validate_study',run,'--verify-only')
        return
    if run.exists() and not a.resume:p.error('Choose a fresh id or use --resume for previously sealed blocks')
    if a.resume and not (run/'invocation.json').is_file():p.error('No CLI checkpoint for this id')
    for mod in ('numpy','scipy','pandas','pyarrow','numba','llvmlite','matplotlib','yaml','pytest','cv2','PIL','jsonschema'):
        if importlib.util.find_spec(mod) is None:raise RuntimeError('Missing '+mod+'; see requirements-research.txt')
    node=shutil.which('node')
    if not node:raise RuntimeError('Install node and Playwright for PDF output')
    subprocess.run([node,'-p',"require.resolve('playwright')"],cwd=ROOT/'scripts',check=True)
    from studies.ledger import log,put,parse,checks,index,check_idx,verify_receipt,digest
    from studies.records import frozen
    run.mkdir(parents=True,exist_ok=True)
    old=Path('runs')/(rid+'_p1')
    if not a.resume:
        put(run/'invocation.json',dict(run=rid,include_phase1=not a.skip_phase1,threads=a.threads,
            python=sys.version,source=digest(Path(__file__)),utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    else:
        orig=parse(run/'invocation.json')
        a.skip_phase1=not orig['include_phase1']
        if (run/'admission_source.json').exists():check_idx(run/'admission_source.json')
    log(run,'Reproduce on '+str(ROOT)+' free GiB '+str(round(shutil.disk_usage(ROOT).free/2**30,1)))
    if not a.skip_phase1:
        if not (old/'complete.json').exists():
            if not old.exists():call('-m','experiments.pipeline','all',old.name)
            elif (old/'accepted.json').exists():call('-m','experiments.pipeline','study',old.name)
            else:raise RuntimeError('Unsealed P1 admission. Preserve evidence and restart with a new run id.')
        if not (old/'report/edition.json').exists():call('-m','src.reporting.publish',old,'--require-pdf')
        if not (old/'verified.json').exists():call('scripts/verify.py',old)
        log(run,'Original phase1 independent regression verified')
    if a.until=='phase1':return
    if not (run/'checks/admission/results.json').exists():checks(run,'admission')
    if not (run/'admission_source.json').exists():put(run/'admission_source.json',index(2))
    if not (run/'admission/proof.json').exists():call('-m','studies.gates',run/'admission')
    verify_receipt(run/'admission/proof.json')
    if not (run/'development/dev_complete.json').exists():call('-m','studies.develop',run)
    verify_receipt(run/'development/dev_complete.json')
    chosen=frozen(run)
    log(run,'Locked dev budget '+str(chosen['budget']['core'])+' cases per seed')
    def stage(k):
        f=run/('phase'+str(k))
        if (f/'numerical_code.json').is_file():check_idx(f/'numerical_code.json')
        if not (f/'numeric.json').is_file():
            call('-m',f'studies.p{k}run',run,'run',*(['--resume'] if f.exists() else []))
        return f
    p2=stage(2)
    if not (p2/'latency.csv').exists():call('-m','studies.p2run',run,'bench')
    if not (p2/'observability/summary.json').exists():call('-m','studies.p2profiles',run)
    if not (p2/'tables/statistics.json').exists():call('-m','studies.p2analysis',run)
    if not (p2/'audit/verification.json').exists():call('-m','studies.p2audit',run)
    if not (p2/'report/edition.json').exists():call('-m','src.paper.p2',run,p2/'report')
    if a.until=='phase2':return
    p3=stage(3)
    if not (p3/'tables/statistics.json').exists():call('-m','studies.p3analysis',run)
    if not (p3/'cases/sealed/complete.json').exists():call('-m','studies.p3cases',run)
    if not (p3/'audit/verification.json').exists():call('-m','studies.p3audit',run)
    if not (p3/'rank_check/check.json').exists():call('-m','studies.p3replica',run)
    if not (p3/'cases/sealed/report/edition.json').exists():call('-m','src.paper.cases',run)
    if not (p3/'report/edition.json').exists():call('-m','src.paper.p3',run,p3/'report')
    if a.until=='phase3':return
    p4=stage(4)
    if not (p4/'tables/statistics.json').exists():call('-m','studies.p4analysis',run)
    if not (p4/'audit/verification.json').exists():call('-m','studies.p4audit',run)
    if not (p4/'posthoc/done.json').exists():call('-m','studies.p4posthoc',run)
    if not (run/'handoff/ue_verified.json').exists():call('-m','scripts.check_ue',run)
    if not (run/'docs/handoff.json').exists():call('-m','scripts.handoff',run)
    if not (p4/'report/edition.json').exists():call('-m','src.paper.p4',run,p4/'report')
    if a.until=='phase4':return
    if not (run/'overview/edition.json').exists():call('-m','scripts.overview',run,run/'overview')
    if not (run/'checks/final/results.json').exists():checks(run,'final')
    call('-m','scripts.validate_study',run,*(['--verify-only'] if (run/'verification.json').exists() else []))
    print('Results',str((ROOT/run/'overview/COMPLETE.pdf').resolve()))


if __name__=='__main__':main()
