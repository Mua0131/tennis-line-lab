"""Portable supplement of numerical cells. One page per table when typeset separately."""
from .book import latex,mdtab,f,pct,num


def supplement(book,sections):
    tabdir=book.tables
    tex=['% Compile with booktabs. Results are conditional unless indicated.']
    md=[]
    j=0
    for title,cols,data in sections:
        for start in range(0,len(data),24):
            j+=1
            rows=data[start:start+24]
            assert all(len(r)==len(cols) for r in rows)
            subtitle=title+' ('+str(start+1)+'-'+str(start+len(rows))+').'
            tex.append(latex(subtitle,book.stem.lower()+'-s'+str(j),cols,rows)+r'\clearpage')
            md.extend(['## '+subtitle,mdtab(cols,rows)])
    (tabdir/'all_conditions.tex').write_text('\n'.join(tex),encoding='utf8')
    (tabdir/'all_conditions.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')


def error_rows(df,tags):
    return [[*[str(r[k]) for k in tags],str(int(r.valid)),f(r.edge_mean),f(r.edge_median),f(r.edge_rmse),f(r.edge_p95),f(r.edge_max),
             f(r.normal_mean),f(r.time_mean,3),pct(r.wrong_rate)] for _,r in df.iterrows()]
