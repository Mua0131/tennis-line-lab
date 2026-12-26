"""Compact and complete table editions. Each displayed value is read from a sealed score table."""
from pathlib import Path
import pandas as pd


def fmt(x,precision=2):
    if pd.isna(x):
        return 'NA'
    if abs(x)<.5*10**(-precision):
        return f'{0:.{precision}f}'
    return f'{x:.{precision}f}'


def ci(row,key,prec=2):
    values = [row[key+s] for s in ('','_lo','_hi')]
    return f'{fmt(values[0],prec)} [{fmt(values[1],prec)}, {fmt(values[2],prec)}]'


def escape(s):
    return str(s).replace('%',r'\%').replace('_',r'\_').replace('&',r'\&')


def edition(folder,stem,items):
    markdown = ['# Phase 1 / L0 / synthetic, pre-contact observations','',
        'Three repeats, one target per independent session. D and Dn compare predictions with the synchronous reference. '
        'Changes subtract paired errors before aggregation. Intervals are paired percentile bootstrap 95% intervals unless specified. '
        'The contact edge is a shared synthetic model. A near-zero printed value may be rounded.','']
    tex = ['% Required: booktabs. Tables may be included separately.',
           '% All estimates are simulation-only. Contact denotes a synthetic swept footprint.']
    count = 0
    for i,(caption,header,rows) in enumerate(items,1):
        assert rows and all(len(row)==len(header) for row in rows)
        markdown += [f'## {i}. {caption}','','| '+' | '.join(header)+' |',
                     '|:---|'+'---:|'*(len(header)-1)]
        tex += [r'\begin{table}[htbp]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
                r'\caption{'+escape(caption)+'}',r'\label{tab:'+stem.replace('_','-')+'-'+str(i)+'}',
                r'\def\PoneTabular{%',r'\begin{tabular}{@{}l'+'r'*(len(header)-1)+'@{}}',
                r'\toprule',' & '.join(map(escape,header))+r' \\',r'\midrule']
        for row in rows:
            markdown.append('| '+' | '.join(map(str,row))+' |')
            tex.append(' & '.join(map(escape,row))+r' \\')
            count += 1
        markdown += ['']
        tex += [r'\bottomrule',r'\end{tabular}}',r'\sbox0{\PoneTabular}',
                r'\ifdim\wd0>\linewidth\footnotesize\setlength{\tabcolsep}{3pt}\sbox0{\PoneTabular}\fi',
                r'\ifdim\wd0>\linewidth\scriptsize\setlength{\tabcolsep}{2pt}\sbox0{\PoneTabular}\fi',
                r'\usebox0',r'\end{table}','']
        if i%3==0:
            tex.append(r'\clearpage')
    for suffix,lines in [('md',markdown),('tex',tex)]:
        (Path(folder)/(stem+'.'+suffix)).write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(tables=len(items),rows=count)


def compact(df,ds):
    out = []
    for noise in [1,0]:
        sub = df[(df.panel=='main')&(df.sigma_px==noise)]
        p = sub[sub.method=='index']
        tab = lambda row:[int(row.fps),fmt(row.frames_B),fmt(row.delay_ms,4)]
        out.append((f'Moved B, frame index timing, {noise} px. Median displacement, absolute normal displacement, and paired error change in mm (95% CI).',
                    ['fps','Frames','ms','D','Dn','Change'],
                    [tab(r)+[ci(r,'D_median'),ci(r,'Dn_median'),ci(r,'delta_median')] for _,r in p.iterrows()]))
        out.append((f'Moved B, frame index timing, {noise} px. Horizontal error distribution and mean absolute normal and time errors. Distance in mm, time in ms.',
                    ['fps','Frames','N','Mean','Median','RMSE','P95','Max','Normal','Time'],
                    [[int(r.fps),fmt(r.frames_B),int(r.valid)]+[fmt(r['xy_'+k]) for k in ['mean','median','rmse','p95','max']]+
                     [fmt(r.normal_mean),fmt(r.time_mean,3)] for _,r in p.iterrows()]))
        items = []
        for _,r in p.iterrows():
            group = sub[(sub.fps==r.fps)&(sub.slot==r.slot)].set_index('method')
            items.append(tab(r)+[ci(group.loc[m],'xy_median') for m in ('index','known','tag')])
        out.append((f'Timing controls, {noise} px. Median horizontal error in mm (95% CI).',
                    ['fps','Frames','ms','Moved / index','Moved / known','Fixed / wrong tag'],items))
    for timing,slot,label in [('index',0,'sync'),('index',3,'one frame ignored'),('known',3,'one frame known')]:
        s = ds[(ds.panel=='main')&(ds.sigma_px==1)&(ds['repeat']=='pooled')&(ds.target=='swept')&
               (ds.bin_mm!='all')&(ds.method==timing)&(ds.slot==slot)]
        out.append((f'Synthetic contact edge, {label}, 1 px. Error rates with Wilson 95% intervals.',
                  ['fps','Bin (mm)','Valid/All','Wrong','In to out','Out to in','Acc. (%)','Err. (%)','95% interval (%)'],
                  [[int(r.fps),r.bin_mm,f'{r.valid}/{r.n}',r.wrong,r.in_to_out,r.out_to_in,fmt(r.accuracy_pct),
                    fmt(r.error_pct),f'[{fmt(r.wilson_low_pct)}, {fmt(r.wilson_high_pct)}]'] for r in s.itertuples()]))
    p = df[(df.panel!='main')&(df.sigma_px==1)&(df.method=='index')&(df.slot==3)]
    out.append(('Sensitivity, moved B, frame index timing, 1 px. Each group uses its own synchronous reference. Distances in mm.',
                ['Panel','fps','ms','Frames/cam','D','Dn','Median','P95','Paired change'],
                [[r.panel,int(r.fps),fmt(r.delay_ms,4),int(r.frames_per_camera),fmt(r.D_median),fmt(r.Dn_median),
                  fmt(r.xy_median),fmt(r.xy_p95),fmt(r.delta_median)] for r in p.itertuples()]))
    return out


def full(df,ds):
    out = []
    for (panel,sigma,method),s in df.groupby(['panel','sigma_px','method'],sort=False):
        label = f'{panel}, {method}, {sigma} px. '
        tab = lambda r:[int(r.fps),fmt(r.delay_ms,4),int(r.valid)]
        for k,caption,unit in [('xy','Horizontal error','mm'),('normal','Absolute baseline-normal error','mm'),
                         ('along','Absolute along-line error','mm'),('time','Absolute first-touch timing error','ms'),
                         ('edge','Absolute contact-edge error','mm'),('D','Displacement vs. sync','mm'),
                         ('Dn','Absolute normal displacement vs. sync','mm'),('delta','Paired change in error vs. sync','mm'),
                         ('vin','Velocity error at first touch','m/s'),('vo_proxy','Release velocity proxy error','m/s')]:
            rows = []
            for _,r in s.iterrows():
                prec = 3 if unit!='mm' else 2
                count = r.edge_valid if k in ('edge','vo_proxy') else r.paired_n if k in ('D','Dn','delta') else r.valid
                rows.append(tab(r)[:2]+[int(count)]+[fmt(r[k+'_'+z],prec) for z in ['mean','median','rmse','p95','max']])
            out.append((label+caption+f' ({unit}).',['fps','Offset (ms)','N','Mean','Median','RMSE','P95','Max'],rows))
        sbin = ds[(ds['repeat']=='pooled')&(ds.panel==panel)&(ds.sigma_px==sigma)&(ds.method==method)&(ds.target=='swept')]
        for fps,subset in sbin.groupby('fps'):
            out.append((label+f'Synthetic contact at {fps} fps. Distances refer to the inside-most edge.',
                     ['Offset (ms)','Bin (mm)','N','Valid','Correct','Wrong','In to out','Out to in','Acc. (%)','Err. (%)'],
                     [[fmt(r.delay_ms,4),r.bin_mm,r.n,r.valid,r.correct,r.wrong,r.in_to_out,r.out_to_in,
                       fmt(r.accuracy_pct),fmt(r.error_pct)] for r in subset.itertuples()]))
    return out


def write_all(folder,df,ds):
    folder.mkdir()
    return dict(paper=edition(folder,'paper_tables',compact(df,ds)),
                all=edition(folder,'all_conditions',full(df,ds)))
