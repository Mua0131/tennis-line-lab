"""Compare two independently verified runs. Wall times and receipt timestamps are never outcomes."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from collections import Counter
import yaml

def h(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def require(x,msg):
    if not x:raise ValueError(str(msg))

def checked(root):
    stamp=root/'artifact_index.json'
    v=load(root/'verification.json')
    require(v['verified'] and v['index_sha256']==h(stamp),('broken index',root.name))
    return load(stamp)

def strip_csv(path,names):
    with path.open(encoding='utf-8-sig',newline='') as f:
        it=csv.DictReader(f)
        require(set(names)<=set(it.fieldnames),(path,names))
        return [{k:v for k,v in x.items() if k not in names} for x in it]

def frozen(path):
    f=yaml.safe_load((path/'development/frozen_thresholds.yaml').read_text(encoding='utf8'))
    del f['timestamp_utc']
    for key in ['dev_p95_seconds_per_ball','rough_solve_seconds_with_margin']:del f['budget'][key]
    return f

def compare(l,r):
    require(l.resolve()!=r.resolve(),'distinct runs required')
    a,b=checked(l),checked(r)
    require(a['sources']==b['sources'],'source mismatch')
    first,second=a['files'],b['files']
    controls={'phase2/sessions.csv':['sha'],
              'phase4/tables/resolved_cost.csv':['training_s'],
              'phase4/models/fit_costs.csv':['training_s'],
              'phase4/mining/costs.csv':['synthesis_s','solver_s','elapsed_s'],
              'phase4/labelled/costs.csv':['full_batch_seconds']}
    omitted={'development/throughput.csv','phase2/latency.csv','phase2/performance.csv'}
    controls_seen={};files={};counts=Counter();mis=[]
    require(frozen(l)==frozen(r),'different selected settings or weights')
    scope=lambda p:p.endswith(('.npz','.csv')) or p in [
           'phase4/mining/probabilities.json','phase4/models/models.json','phase4/models/arms.json']
    aa={k for k in first if scope(k)};bb={k for k in second if scope(k)}
    require(aa==bb,('missing or excess artifacts',sorted(aa^bb)[:10]))
    for k in sorted(aa):
        if k in omitted or k.startswith('phase2/benchmark/'):
            omitted.add(k);continue
        if k in controls:
            left=strip_csv(l/k,controls[k]);right=strip_csv(r/k,controls[k])
            if left!=right:mis.append(k)
            controls_seen[k]=len(left)
        else:
            if first[k]!=second[k]:mis.append(k)
            files[k]=first[k]
            counts[Path(k).suffix]+=1
    require(not mis,('numerical differences',len(mis),mis[:12]))
    require(set(controls_seen)==set(controls),'incomplete CSV control check')
    def stmt(x):return load(x/'verification.json')['evidence']
    e,f=stmt(l),stmt(r)
    for key in ('scientific_tables','gates','b3_nominal_max_mm','data_partition','handoff','validator_tests'):
        require(e[key]==f[key],('different certificates',key))
    require(e['phase1']['source_tables']==f['phase1']['source_tables'],'P1 changes')
    snap=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(passed=True,first=l.name,second=r.name,run_sha256=[h(x/'verification.json') for x in (l,r)],
        seed_policy='same seeds and parents, no new inferential sample',verified_sources=len(a['sources']),
        index_of_matches_sha256=snap,identical_npz=counts['.npz'],identical_csv=counts['.csv'],
        identical_model_json=counts['.json'],equal_csv_after_dropping_bookkeeping=controls_seen,
        ignored_columns=controls,excluded_runtime_csv=sorted(omitted),same_hyperparameters_and_fits=True,
        p1_rerun=f['phase1'].get('matching_tables',False),phase1_summary_sha256=e['phase1']['source_tables'],
        method='Compare two independently re-read SHA-256 indexes and all non-timing fields in mixed tables.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path);p.add_argument('second',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    res=compare(a.first,a.second)
    print('Matched',res['verified_sources'],'source inputs,',res['identical_npz'],'NPZ,',res['identical_csv'],'CSV,',
          len(res['equal_csv_after_dropping_bookkeeping']),'mixed CSV and',res['identical_model_json'],'model JSON')
    if a.out:
        with a.out.open('x',encoding='utf8') as w:w.write(json.dumps(res,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
