"""Build paired slide-sized A4 pages and Markdown from one content source."""
from pathlib import Path
from html import escape
import base64,json,os,shutil,re,sys,subprocess,csv
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from src.config import ROOT
from studies.ledger import digest,parse,manifest,read_rows

COLORS=['#006FA5','#C64B00','#008761','#7C5499','#4A6371','#D49300','#54ACCC','#9C527F']
BLUE,ORANGE,GREEN,PURPLE,GREY,GOLD=COLORS[:6]
NAMES={'B1raw':'B1 raw','B1':'B1-C','B2':'B2','B2clock':'B2 + dt','B3nominal':'B3 raw','B3fixed':'B3 fixed','B3matched':'B3 + dt','Ours':'Ours'}
SOURCES={'Xiao et al. · ICRA 2024':'https://arxiv.org/pdf/2401.17185#page=3',
         'Angelopoulos & Bates':'https://arxiv.org/pdf/2107.07511#page=5',
         'ITF ELC v28 §7.5.1.4':'https://www.itftennis.com/media/14686/elc-evaluation-procedures-v28-june-2025.pdf#page=15',
         'Selective classification':'https://arxiv.org/abs/1705.08500',
         'ITF Rules 2026':'https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf#page=5'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y',
    'grid.color':'#d9e4e6','grid.linewidth':.65,'axes.titleweight':'bold','axes.titlepad':10,'axes.titlesize':11,
    'axes.labelsize':10,'legend.fontsize':9,'axes.labelcolor':'#223E48','text.color':'#152F3B','xtick.color':'#314D57',
    'ytick.color':'#314D57','lines.linewidth':1.65,'xtick.major.size':0,'ytick.major.size':0,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'TennisLab-v1','savefig.facecolor':'white'})


def sub(n=1,h=3.8,width=9.3,rows=1):
    return plt.subplots(rows,n,figsize=(width,h),layout='constrained')


def read(root,name):
    return pd.read_csv(root/(name+'.csv'),encoding='utf-8-sig',float_precision='round_trip',low_memory=False)


def f(x,d=2):
    if x is None or str(x) in ('NA','', 'nan') or pd.isna(x):return 'NA'
    x=float(x)
    if not np.isfinite(x):raise ValueError(x)
    return f'{x:.{d}f}' if abs(x)>=.5*10**(-d) else f'{0.:.{d}f}'


def pct(x,d=2):
    from decimal import Decimal,ROUND_HALF_UP
    if pd.isna(x) or str(x)=='NA':return 'NA'
    value=Decimal(str(round(float(x)*100,11))).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP)
    return format(value,'f')+'%'
def num(x):return format(int(x),',')
def plus(x,d=2):return ('+' if float(x)>.5*10**(-d) else '')+f(x,d)
def ci(a,k,d=2):
    return f(a[k],d)+' ['+f(a[k+'_lo'],d)+', '+f(a[k+'_hi'],d)+']'
def ci2(a,k,d=2):return '['+f(a[k+'_lo'],d)+', '+f(a[k+'_hi'],d)+']'
def pick(df,**terms):
    for k,v in terms.items():df=df[df[k]==v]
    if len(df)!=1:raise KeyError((str(terms),len(df)))
    return df.iloc[0]


def field(x,k):
    return str(x[k]).replace('_',' ')


def ordered(df,keys,col='method'):
    a=df.set_index(col).reindex(keys)
    if a.index.has_duplicates:raise ValueError('bad series')
    return a.reset_index()


def bars(ax,x,y,lo,hi,c=BLUE,label=None,mark='o',line=True):
    ax.plot(x,y,ls='-' if line else 'None',lw=1.8,marker=mark,ms=5,color=c,label=label)
    # Draw actual asymmetric interval endpoints, even when a percentile interval excludes its point.
    ax.vlines(x,lo,hi,color=c,lw=1.1,zorder=3)
    ax.plot(x,lo,ls='',marker='_',color=c,ms=6)
    ax.plot(x,hi,ls='',marker='_',color=c,ms=6)


def tex(v):
    s=str(v).replace('−','-').replace('×','x').replace('±','+/-').replace('→',' to ').replace('≤','<=').replace('≥','>=')
    assert s.isascii(),repr(s)
    for x in ['&','%','_','#','$']:s=s.replace(x,chr(92)+x)
    return s


def latex(title,key,labels,rows):
    esc=chr(92)
    header=' & '.join(map(tex,labels))+' '+esc*2
    data='\n'.join(' & '.join('{'+tex(x)+'}' for x in r)+' '+esc*2 for r in rows)
    return r"""\begin{table}[htbp]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{"""+tex(title)+r"""}
\label{tab:"""+key+r"""}
\def\ResearchTable{\begin{tabular}{@{}l"""+'r'*(len(labels)-1)+r"""@{}}
\toprule
"""+header+'\n'+r"""\midrule
"""+data+'\n'+r"""\bottomrule
\end{tabular}}
\sbox0{\ResearchTable}
\ifdim\wd0>\linewidth\footnotesize\setlength{\tabcolsep}{3pt}\sbox0{\ResearchTable}\fi
\ifdim\wd0>\linewidth\scriptsize\setlength{\tabcolsep}{2pt}\sbox0{\ResearchTable}\fi
\ifdim\wd0>\linewidth\tiny\setlength{\tabcolsep}{1.8pt}\sbox0{\ResearchTable}\fi
\usebox0
\end{table}
"""


def mdtab(head,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head,[':--']+['--:']*(len(head)-1),*rows])


def figsave(fig,folder,name):
    folder.mkdir(exist_ok=True,parents=True)
    for ext,prefs in [('png',{'dpi':300}),('pdf',{'metadata':{'CreationDate':None,'ModDate':None}}),
                      ('svg',{'metadata':{'Date':None}})]:
        fig.savefig(folder/(name+'.'+ext),**prefs)
    plt.close(fig)


class Book:
    def __init__(self,run,folder,stem,title,label):
        self.run=run
        self.folder=folder
        folder.mkdir(parents=True,exist_ok=True)
        self.stem=stem
        self.title=title
        self.label=label
        self.pages=[]
        self.md=['# '+title]
        self.tabs=[]
        self.charts=[]
        self.figure_dir=folder/'figures'
        self.tables=folder/'tables'
        self.tables.mkdir(exist_ok=True)
        self.figure_dir.mkdir(exist_ok=True)
        self.date=parse(run/'phase2/numeric.json')['completed'][:10]
    def page(self,topic,title):
        self.pages.append([topic,title,[]])
        self.md+=['## '+title]
    def node(self,html,md):
        self.pages[-1][2].append(html)
        self.md.append(md)
    def p(self,txt,kind=''):
        self.node('<p class="'+kind+'">'+escape(txt)+'</p>',txt)
    def lead(self,x):self.p(x,'lead')
    def note(self,x):self.p(x,'muted')
    def h(self,x):self.node('<h2>'+escape(x)+'</h2>','### '+x)
    def box(self,x):self.node('<blockquote>'+escape(x)+'</blockquote>','> '+x)
    def math(self,x):self.node('<div class="formula">'+escape(x)+'</div>','**'+x+'**')
    def links(self,keys):
        parts=[list(SOURCES.items())[k] for k in keys]
        self.node('<p class="muted">'+'　·　'.join('<a href="'+url+'">'+escape(label)+'</a>' for label,url in parts)+'</p>',
                  ' · '.join('['+s+']('+u+')' for s,u in parts))
    def tab(self,headers,rows,caption=None,eng=None,em=None,tight=False,engrows=None):
        assert all(len(x)==len(headers) for x in rows)
        tag='tight' if tight else ''
        body='<table class="'+tag+'"><thead><tr>'+''.join('<th>'+escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'
        for j,row in enumerate(rows):
            sel=' class="hit"' if em is not None and (j==em or (isinstance(em,list) and j in em)) else ''
            body+='<tr'+sel+'>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>'
        self.node(body+'</tbody></table>',mdtab(headers,rows))
        if caption is not None and eng:
            vals=engrows if engrows is not None else rows
            assert len(eng)==len(headers)
            self.tabs.append((caption,eng,vals))
    def fig(self,stem,caption):
        assert (self.figure_dir/(stem+'.pdf')).is_file()
        code=base64.b64encode((self.figure_dir/(stem+'.svg')).read_bytes()).decode()
        self.charts.append(stem)
        c='图 '+str(len(self.charts))+'　'+caption
        self.node('<figure><img alt="'+escape(stem)+'" src="data:image/svg+xml;base64,'+code+'"><figcaption>'+escape(c)+'</figcaption></figure>',
                '!['+c+'](figures/'+stem+'.png)\n\n'+c)
    def write(self,make_pdf=True):
        html=[]
        nav=[]
        for j,(topic,title,items) in enumerate(self.pages,1):
            nav.append(f'<a href="#s{j}"><i>{j:02d}</i>{escape(title)}</a>')
            html.append(f'<section id="s{j}"><header><b>TENNIS LAB　 /　 {self.label}</b><span>{escape(topic)}</span></header>'
               +'<article><h1>'+escape(title)+'</h1>'+''.join(items)+'</article>'
               +f'<footer><span>多目网球近线落点重建　 ·　 合成实验　　 {self.date}　 /　 {self.run.name}</span><strong>{j:02d}　/　{len(self.pages):02d}</strong></footer></section>')
        css=(ROOT/'src/reporting/report.css').read_text(encoding='utf8')
        doc='<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>'+escape(self.title)+'</title><style>'+css+'</style></head>'
        doc+='<body><nav><small>TENNIS LAB</small><h3>'+self.label+'</h3>'+''.join(nav)+'</nav><main>'+''.join(html)+'</main></body></html>'
        (self.folder/(self.stem+'.html')).write_text(doc,encoding='utf8')
        (self.folder/(self.stem+'.md')).write_text('\n\n'.join(self.md)+'\n',encoding='utf8')
        latexes=['% Independent simulation study. Use booktabs.']
        flat=[]
        for i,(title,head,rows) in enumerate(self.tabs,1):
            key=self.stem.lower().replace('_','-')+'-'+str(i)
            latexes.append(latex(title,key,head,rows))
            flat+=['## '+title,mdtab(head,rows)]
        (self.tables/'paper_tables.tex').write_text('\n'.join(latexes),encoding='utf8')
        (self.tables/'paper_tables.md').write_text('\n\n'.join(flat)+'\n',encoding='utf8')
        if make_pdf:print_document(self.folder,self.stem)
        edition=dict(stem=self.stem,title=self.title,figures=self.charts,pages=[p[1] for p in self.pages],
                     tables=len(self.tabs),figures_dpi=300,run=self.run.name)
        (self.folder/'edition.json').write_text(json.dumps(edition,ensure_ascii=False,indent=2),encoding='utf8')
        print(self.stem,len(self.pages),'pages',len(self.charts),'figures',len(self.tabs),'table groups',flush=True)


def print_document(folder,stem):
    chrome=next((p for p in [os.getenv('CHROME_PATH'),shutil.which('google-chrome'),shutil.which('chromium'),
        'C:/Program Files/Google/Chrome/Application/chrome.exe',
        'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'] if p and Path(p).is_file()),None)
    if not chrome:raise FileNotFoundError('No Chrome/Edge executable for PDF generation')
    subprocess.run([shutil.which('node'),str(ROOT/'scripts/print_study.cjs'),str(folder.resolve()),chrome,stem],cwd=ROOT,check=True)
