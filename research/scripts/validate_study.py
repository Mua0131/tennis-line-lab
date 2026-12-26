"""Final audit of a complete local study. Result arrays are re-read, never scored afresh."""
from __future__ import annotations
import csv,hashlib,io,json,os,sys,math,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
import yaml
from src.config import ROOT
from studies.ledger import digest,put,parse,check_idx,read_rows,now,SEEDS
from scripts.overview import pdf_python
from scripts.integrity import scan,safe_ref,require,check

def source_hash():
    paths=[ROOT/'requirements.lock',ROOT/'requirements-research.txt',ROOT/'pyproject.toml']
    for name in ['studies','src','scripts','configs','tests','experiments','protocols','schemas','evidence']:
        for p in (ROOT/name).rglob('*'):
            if p.is_file() and not {'__pycache__','node_modules','.pytest_cache'}.intersection(p.parts):
                if p.suffix.lower() in ['.py','.cjs','.json','.yaml','.csv','.md','.css','.toml','.ps1']:
                    paths.append(p)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(set(paths))}

def tests(run):
    out={}
    for name,minimum in [('admission',103),('p3_admission',124),('p4_admission',129),('final',137)]:
        folder=run/'checks'/name
        raw=parse(folder/'results.json')
        tree=ET.parse(folder/'pytest.xml')
        require(raw==tree.find('.//testsuite').attrib,(name,'XML mismatch'))
        n=int(raw['tests'])
        require(n>=minimum and len(tree.findall('.//testcase'))==n and
                all(int(raw[k])==0 for k in ['errors','skipped','failures']),('pytest',name,raw))
        require((folder/'pytest.log').stat().st_size>0,folder)
        out[name]=n
    return out

def integrity(run,idx):
    checked=0
    def match(path,h):
        nonlocal checked
        key=path.relative_to(run).as_posix()
        require(isinstance(h,str) and len(h)==64 and idx.get(key)==h,('dependency',key))
        checked+=1
    for key in idx:
        path=run/key
        if path.name not in ['done.json','complete.json','numeric.json','proof.json','dev_complete.json',
                 'statistics.json','ue_verified.json','handoff.json','check.json','dev_lock.json','cal_lock.json']:continue
        d=parse(path)
        for field in ('files','receipts','sources'):
            if field not in d:continue
            require(isinstance(d[field],dict) and d[field],('index',path,field))
            for k,h in d[field].items():match(safe_ref(path.parent,k),h)
    p2,p3,p4=[run/('phase'+str(i)) for i in (2,3,4)]
    check_idx(run/'admission_source.json')
    h=run/'development/frozen_thresholds.yaml'
    match(h,parse(run/'development/dev_complete.json')['frozen_sha'])
    previous=run/'development/dev_complete.json'
    for stage in [p2,p3,p4]:
        check_idx(stage/'numerical_code.json')
        start=parse(stage/'start.json')
        match(h,start['threshold_hash']);match(stage/'numerical_code.json',start['lock'])
        match(previous,start['prerequisite'])
        previous=stage/'audit/verification.json'
        if stage==p2:continue
        num=parse(stage/'numeric.json')
        for key in ['dev','cal']:
            lock=stage/(key+'_lock.json')
            match(lock,num[key])
            if stage==p3:match(h,parse(lock)['model'])
            else:match(stage/'models/models.json',parse(lock)['weights'])
        require(parse(stage/'dev_lock.json')['at']<parse(stage/'cal_lock.json')['at']<num['completed'],stage)
        for name in (stage/'records/sealed').glob('*/*/done.json'):
            require(parse(name)['scored_at']>=parse(stage/'cal_lock.json')['at'],('early score',name))
    m=parse(p2/'numeric.json')
    match(p2/'sessions.csv',m['sessions_hash']);match(p2/'cells.json',m['cells_hash'])
    sessions=read_rows(p2/'sessions.csv')
    require(len(sessions)==m['file_receipts']==m['conditions']*len(SEEDS),'incomplete phase 2')
    for row in sessions:
        match(p2/'records'/row['condition']/row['seed']/'done.json',row['sha'])
    match(p3/'numerical_code.json',parse(p3/'g4.json')['source'])
    match(p4/'models/models.json',parse(p4/'numeric.json')['models'])
    match(h,parse(p4/'mining/complete.json')['model'])
    return checked

def gates(run):
    g=parse(run/'admission/gate.json');g4=parse(run/'phase3/g4.json')
    checks={f'G{k}':g[f'G{k}'] for k in [0,1,2,3,5]}
    checks.update(G4=g4['G4'])
    require(all(v is True for v in checks.values()) and g4['G5'],'failed gate')
    require(g['max_mm']<.1 and g['steps']>=3 and g['derivative_blocks']>=1 and g['linear_solves']>0,g)
    rows=read_rows(run/'admission/ideal.csv')
    needed=[z for z in rows if int(z['required'])]
    require(sum(int(t['n']) for t in needed)==g['numerical_reads'],'wrong count of required ideal tests')
    require(needed and all(int(t['passed']) and not int(t['invalid']) and float(t['max_mm'])<.1 for t in needed),'ideal')
    for meth in ['B1','B2','B3fixed','B3matched','Ours']:
        require({int(t['cameras']) for t in needed if t['method']==meth}=={2,3,4},('views',meth))
    unpassed=[x for x in rows if not int(x['passed'])]
    require(all(x['method']=='B1raw' and not int(x['required']) for x in unpassed) and
            len(unpassed)==g['diagnostic_raw_fails'],'unlisted diagnostic failure')
    groups=g4['records']
    require({(x['views'],x['seed']) for x in groups}=={(i,s) for i in (2,3,4) for s in SEEDS},'G4 camera groups')
    require(all(x['positive_eig']>0 and x['schur_max']<1e-6 for x in groups),'G4 covariance')
    after=read_rows(run/'development/postmapping.csv')
    require(len(after)==18 and all(not int(z['failed']) and float(z['max_mm'])<.1 for z in after),'postmapping')
    return dict(gates=checks,ideal_max_mm=g['max_mm'],ideal_required_reads=g['numerical_reads'],
                learned_max_mm=max(float(z['max_mm']) for z in after),
                derivative_blocks=g['derivative_blocks'],derivative_steps=g['steps'],
                diagnostic_B1raw_groups_failed=len(unpassed),diagnostic_B1raw_part_of_acceptance=False,
                schur_checks=len(groups))

def separation(run,cfg):
    from src.acquisition.panel import session_ids
    # Use the actual admitted ID intervals. Repeated measurements are allowed only inside a single P2 panel.
    seen={};n=0
    def add(phase,item,origin):
        nonlocal n
        n+=1
        first=int(item.get('first',item.get('start_id',-1)))
        last=int(item.get('last',item.get('end_id',-1)))
        role=item['role'];seed=item['seed']
        tag=item.get('panel',item.get('batch',(first//10000000)%100000))
        check=session_ids(phase,role,tag,seed,0,item['n'])
        require(first==int(check[0]) and last==int(check[-1]),('ID contract',origin,first,last,tag))
        v=(phase,role,seed,tag)
        if first in seen:
            require(phase==2 and origin.startswith('phase2/records/') and seen[first][1]==v and
                    seen[first][2].startswith('phase2/records/'),('ID reuse',origin,first))
            last=max(seen[first][0],last)
        seen[first]=(last,v,origin)
    for x in cfg['ids']:add(2,x,'development')
    for k in (2,3,4):
        for p in sorted((run/f'phase{k}').rglob('input.json')):
            m=parse(p)
            if 'role' not in m:continue
            add(k,m,p.relative_to(run).as_posix())
    prev=-1;counts=Counter()
    for first,(last,v,orig) in sorted(seen.items()):
        require(first>prev,('overlapping intervals',first,v,orig))
        prev=last
        counts[str(v[0])+'_'+v[1]]+=last-first+1
    require({'2_fit','2_dev','2_test','3_cal','3_test','3_shift','4_fit','4_dev','4_mine',
             '4_cal','4_test','4_hard_test'}<=set(counts),counts)
    return dict(input_ledgers=n,disjoint_ranges=len(seen),by_role_including_followup=dict(counts),
        statement='No overlap of the recorded input ranges, apart from paired P2 conditions. MC checked by P3 audit.')

def measurements(run,cfg):
    p2,p3,p4=[run/f'phase{k}' for k in (2,3,4)]
    x,y,z=[parse(p/'audit/verification.json') for p in [p2,p3,p4]]
    require(x['ok'] and y['verified'] and y['test_after_cal'] and z['verified'],'scientific audits')
    b=cfg['budget']
    require(b['bootstrap']==5000 and b['core']>=1500 and cfg['seeds']==list(SEEDS),b)
    require(x['checked_rows']==parse(p2/'numeric.json')['scores'],'row count')
    require(parse(p2/'tables/statistics.json')['bootstrap']==parse(p3/'tables/statistics.json')['B']
            ==parse(p4/'tables/statistics.json')['draws']==b['bootstrap'],'bootstrap')
    for k,home in enumerate([p2,p3,p4],2):
        table=home/'tables'
        stats=read_rows(table/'summary.csv')
        fields=[m+'_'+op for m in ('xy','edge','normal','time') for op in ('mean','median','rmse','p95','max')]
        for a in stats:
            require(int(a['valid'])+int(a['invalid'])==int(a['n']),(home,'denominator'))
            if int(a['valid']):
                require(all(0<=float(a[k])<float('inf') for k in fields),(home,'summary'))
                for m in ('xy','edge','normal','time'):
                    require(float(a[m+'_median'])<=float(a[m+'_p95'])<=float(a[m+'_max']),(home,m))
        dc=read_rows(table/'decisions.csv')
        require({'all','[0,5)','[5,20)','[20,50]'}<={q['bin'] for q in dc},('bins',k))
        for q in dc:
            require(int(q['correct'])+int(q['wrong'])==int(q['valid']) and
                    int(q['valid'])+int(q['failed'])==int(q['n']),('decision counts',k,q))
        if k==2:
            require({q['method'] for q in stats if q['group']=='A'}=={f'A{j:03b}' for j in range(8)},'ablation')
            require({'C','V','A','B','O','I','F1','F2','F3','F4','F5','F6','F7'}<={q['group'] for q in stats},'cells')
            main={q['method'] for q in stats if q['condition']=='C_window_warm' and int(q['n'])==3*b['core']}
            require({'B1raw','B1','B2','B3nominal','B3fixed','B3matched','Ours'}<=main,main)
            require(len(read_rows(table/'anomalies.csv'))>0,'candidate diagnostics')
            continue
        if k==3:
            require(len(stats)==14 and sum(int(t['n']) for t in stats)==y['sets'],'P3 counts')
        else:
            require({'Reference','Anchor','Hard'}=={q['domain'] for q in stats} and
                     {'Base','Random','Stratified','Targeted','NoUpdate'}=={q['arm'] for q in stats},'P4 arms')
            require({int(q['base']) for q in stats}=={500,1000,2000,4000},'P4 label budgets')
            require(len({q['model'] for q in stats})==32,'P4 fitted models')
        c=read_rows(table/'coverage.csv')
        for row in c:
            if int(row['eligible'])>0:
                require(abs(float(row['coverage'])-int(row['hit'])/int(row['eligible']))<2e-12,('coverage',k,row))
        quantiles=read_rows(table/'quantiles.csv')
        for row in quantiles:
            m=int(row['count' if k==3 else 'm']);t=int(row['nominal'])
            require(int(row['index' if k==3 else 'k'])==((m+1)*t+99)//100,('rank',row))
        require({q['nominal'] for q in c}=={'90','95'} and
                {'Gaussian','MahalanobisCP','EuclideanCP','EdgeCP'}<={q['method'] for q in c},('sets',k))
        pol=read_rows(table/'policy.csv')
        require(set(q['policy'] for q in pol)=={'binary','cp','sigma','fixed'},('policy',k))
        for row in pol:
            require(int(row['auto'])+int(row['manual'])==int(row['n']),('risk counts',row))
            if int(row['auto']):require(abs(float(row['risk'])-int(row['wrong'])/int(row['auto']))<1e-12,row)
    mc=[s for s in read_rows(p3/'mc/summary.csv') if s['scope']=='pooled']
    require(len(mc)==5 and sum(int(r['n']) for r in mc)==y['solves']==3*5*b['mc_cases']*b['mc_resamples'],'MC')
    require(parse(p3/'rank_check/design.json')['post_hoc'] and parse(p3/'rank_check/check.json')['disjoint_unique']>0,'followup')
    for name in ('dev','sealed'):
        case=p3/'cases'/name
        counts=Counter()
        rows=read_rows(case/'top15.csv')
        for r in rows:
            counts[r['scope'],r['ranking']]+=1
            require(1<=int(r['rank'])<=min(15,int(r['candidates'])),('bad rank',name))
        require(counts['full','confident_wrong']==15 and counts['full','edge']==15,('case lists',counts))
        require(all(counts[t['scope'],t['ranking']]==min(15,int(t['candidates'])) for t in rows),('truncation',name))
    require(z['no_update_rows']>0 and z['session_ids']>0,'P4 control')
    require(parse(p4/'posthoc/done.json')['diagnostic_only'] and
          parse(p4/'numeric.json')['network']==parse(p4/'direction/done.json')['network'],'network gate')
    return dict(P2_rows=x['checked_rows'],P3_sets=y['sets'],P3_MC=y['solves'],P4_rows=z['scored_rows'],
                P4_negative_control=z['no_update_rows'],P4_network=parse(p4/'numeric.json')['network'])

def reports(run):
    docs={'Phase2':run/'phase2/report','Phase3':run/'phase3/report','Phase4':run/'phase4/report',
          'Phase3_Dev':run/'phase3/cases/dev/report','Phase3_Sealed':run/'phase3/cases/sealed/report',
          'EXPERIMENTS_REPORT':run/'overview'}
    tables={};images=0;clearance=[];chapters={}
    for stem,d in docs.items():
        ed=parse(d/'edition.json');layout=parse(d/(stem+'.layout.json'))
        require(len(ed['pages'])==len(layout['report']) and ed['stem']==stem and ed['run']==run.name,stem)
        require(layout['valid_images'] and len(ed['figures'])==layout['images'],('images',stem))
        chapters[stem]=len(ed['pages'])
        for row in layout['report']:
            require(row['free']>=12 and not row['overflow'],('print layout',stem,row))
            clearance.append(int(row['free']))
        for ext in ('.md','.html','.pdf'):
            require((d/(stem+ext)).stat().st_size>500,stem+ext)
        md=(d/(stem+'.md')).read_text(encoding='utf8')
        for name in ed['figures']:
            root=d/'figures'
            require('figures/'+name+'.png' in md,('link',name))
            with Image.open(root/(name+'.png')) as pic:
                require(pic.width>=1500 and min(pic.info['dpi'])>=299.8,('raster',stem,name))
                pic.verify()
            svg=ET.parse(root/(name+'.svg')).getroot()
            require(svg.tag.endswith('svg') and not any(e.tag.endswith('}image') for e in svg.iter()),('svg',stem,name))
            images+=1
        types=['paper_tables']+(['all_conditions'] if stem in ['Phase2','Phase3','Phase4'] else [])
        for name in types:
            key=stem+'/'+name
            code=(d/'tables'/(name+'.tex')).read_text(encoding='utf8')
            cnt=code.count(r'\begin{table}')
            require(cnt>0 and all(code.count(k)==cnt for k in [r'\end{table}',r'\toprule',r'\midrule',r'\bottomrule']),key)
            require((d/'tables'/(name+'.md')).stat().st_size>15,key)
            if name=='paper_tables':require(cnt==ed['tables'],key)
            tables[key]=cnt
    command=[pdf_python(),'-B',str(ROOT/'scripts/pdf_dossier.py'),'verify',str(run),str(run/'overview')]
    pdf=json.loads(subprocess.check_output(command,encoding='utf8'))
    require(pdf['standalone_vector_files']==images,'missing vector checks')
    return dict(pdf=pdf,editions=chapters,clearance_min_px=min(clearance),png_svg_pdf_triples=images,
                booktabs=tables,booktabs_table_count=sum(tables.values()))

def handoff(run):
    d=run/'docs';hd=run/'handoff'
    proof=parse(hd/'ue_verified.json')
    need=[d/f for f in ['ue_hard_sample_manifest.json','ue_hard_sample_manifest.md','real_capture_checklist.md',
                         'real_capture_log.csv','board_projection.csv','data_bridge.md','ue_roundtrip.csv']]
    require(all(x.is_file() for x in need),'missing handoff file')
    require(digest(need[0])==digest(hd/need[0].name),'manifest mismatch')
    require(not proof['engine_launched'] and not proof['physical_camera'] and proof['cases']==64 and
            proof['in_view']==proof['frames']==3200 and proof['max_px']<1e-6 and proof['pinhole_max_px']<1e-6,'UE')
    # Independently recover the two distinct P1 estimands from the full table, not the checklist input.
    full=read_rows(ROOT/'evidence/p1/main_all.csv')
    pair=[r for r in full if r['score']=='main_120_1_3_index']
    require(len(pair)==1,'P1 paired reference')
    point=pair[0]
    shift=f"{float(point['D_median']):.2f} mm"
    change=f"{float(point['delta_median']):.2f} mm"
    text=(d/'real_capture_checklist.md').read_text(encoding='utf8')
    require('两次落点估计的水平间距中位数为 '+shift in text and
            '前者减后者的中位数为 '+change in text,'displacement vs change in absolute error')
    cfg=parse(need[0])
    require(len(cfg['cells'])==64 and cfg['source_run']==run.name,'UE plan')
    return {key:proof[key] for key in ['cases','frames','max_px','pinhole_max_px','engine_launched','physical_camera']}

def previous(run):
    root=ROOT/'evidence/p1'
    legacy=parse(root/'verified_numerical.json')
    mark={'original_id':legacy['run_id'],'admitted_ideal_reads':legacy['ideal_reads'],
          'source_tables':{k:digest(root/k) for k in ('main_all.csv','midterm.csv')}}
    if (run/'invocation.json').is_file() and parse(run/'invocation.json')['include_phase1']:
        p=run.with_name(run.name+'_p1')
        v=parse(p/'verified.json')
        for k,h in mark['source_tables'].items():
            require(digest(p/'tables'/k)==h,('phase1 historical table mismatch',k))
        require(v['paired_rows']==legacy['paired_rows'] and v['ideal_reads']==legacy['ideal_reads'],'Phase1')
        mark.update(repeated=True,run_id=p.name,matching_tables=True,verified_sha=digest(p/'verified.json'))
    else:
        mark.update(repeated=False)
    return mark

def audit(run,verify=False):
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    require(run.resolve().parent==ROOT/'runs','Use the original run folder')
    from scripts.qualify import supplement
    cert=run/'verification.json';stamp=run/'artifact_index.json'
    if verify:
        require(cert.exists() and stamp.exists() and (run/'checks/validation/done.json').is_file(),'Incomplete certificate')
        saved=parse(cert)
        require(saved['index_sha256']==digest(stamp),'changed checksum index')
        require(parse(stamp)['sources']==source_hash(),'changed source')
    else:require(not cert.exists(),'Never overwrite a certificate')
    qa=supplement(run)
    require(qa['additional_only'] and qa['max_mm']<.1 and qa['source']==digest(ROOT/'scripts/qualify.py'),'secondary checks')
    suite=tests(run)
    gate=gates(run)
    cfg=yaml.safe_load((run/'development/frozen_thresholds.yaml').read_text(encoding='utf8'))
    print('Gates, tests and supplementary nominal-clock regression verified.',flush=True)
    design=separation(run,cfg)
    results=measurements(run,cfg)
    bridge=handoff(run)
    prior=previous(run)
    print('Role boundaries, denominators, calibration, sampling and handoff verified.',flush=True)
    books=reports(run)
    print('Inspected',books['pdf']['book']['pages'],'book pages,',books['png_svg_pdf_triples'],'chart triples.',flush=True)
    idx,stats=scan(run)
    require(stats['blank_cells']==0 and stats['.npz'] and stats['numeric_elements'],'incomplete results')
    links=integrity(run,idx)
    evidence=dict(project=run.name,gates=gate,pytest=suite,validator_tests=qa['validator_tests'],
         b3_nominal_extra_reads=qa['numerical_reads'],b3_nominal_max_mm=qa['max_mm'],
         data_partition=design,scientific_tables=results,file_checks=stats,receipt_links=links,
         output_checks=books,handoff=bridge,phase1=prior,
         finite_values=True,empty_csv_cells=stats['blank_cells'],missing_required_files=0,
         limitations=['P2 to P4 use finite arrays and explicit status masks.',
           'NA is structural for undefined metrics. The open-ended distance band is a label.',
           'Historical P1 compact visibility masks are outside the P2 to P4 numerical record.',
           'Controlled simulation only. No camera recordings, UE runtime, or certification tested.'])
    index={'files':idx,'sources':source_hash()}
    if verify:
        require(parse(stamp)==index,'existing artifact index differs')
        require(saved['evidence']==evidence,'certificate differs')
    else:
        if stamp.exists():require(parse(stamp)==index,'unsealed prior index mismatch')
        else:put(stamp,index)
        put(cert,dict(verified=True,utc=now(),index_sha256=digest(stamp),evidence=evidence))
    print('PASS',run,'files',len(idx),'receipt links',links,'sha256',digest(cert),flush=True)
    return evidence

if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('run',type=Path);arg.add_argument('--verify-only',action='store_true')
    args=arg.parse_args();audit(args.run,args.verify_only)
