"""Coverage and selective classification figures, from source tables or sealed outputs."""
from .book import *
from .cases import DOMAIN
from matplotlib.patches import Ellipse
from src.statistics.paired import wilson
from .book import COLORS

ENG=['ID','Narrow','3 views','4 views','Long exp.','Offset','Jitter','Jump','Time mix','Fast','Shallow','Fast low','Material','Multiple']
PN=['binary','fixed','sigma','cp']
EL=['Binary','Fixed band','Raw SD','Edge CP']
PL=['强制二元','固定距离','原始标准差','共形边缘']
MC=['detector','calibration','clock','contact','all']


def bars95(ax,q,keys,label,positions,co=BLUE,marker='o',val='coverage',prefix='conditional'):
    z=ordered(q,keys,'domain')
    bars(ax,positions,100*z[val],100*z[prefix+'_lo'],100*z[prefix+'_hi'],co,label,marker,False)


def draw_risk(ax,root,domain,showlegend=False):
    with np.load(root/(domain+'.npz')) as data:
        for j,k in enumerate(PN):
            v=data[k]
            if not len(v):continue
            c=[GREY,ORANGE,GREEN,BLUE][j];mk='X^so'[j]
            if k!='binary':
                chosen=np.unique(np.minimum(len(v)-1,np.searchsorted(v[:,0],np.linspace(.02,v[-1,0],350))))
                ax.plot(100*v[chosen,0],100*v[chosen,1],color=c,lw=1.35,alpha=.93,ls=['-','--',':','-'][j])
                pick0=np.arange(.5+j*.013,v[-1,0],.09)
                z=v[np.minimum(len(v)-1,np.searchsorted(v[:,0],pick0))]
            else:z=v
            conf=np.array([wilson(k1,n) for k1,n in z[:,2:4]])
            bars(ax,100*z[:,0],100*z[:,1],100*conf[:,0],100*conf[:,1],c,EL[j],mk,False)
    ax.set(xlabel='Automatic fraction (%)',ylabel='Wrong among automatic (%)',xlim=(-1,105))
    ax.set_ylim(bottom=-.025*ax.get_ylim()[1])
    if showlegend:ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=8,columnspacing=.8,handletextpad=.3)


def graphics(folder,home,t,c,s,w,rep):
    m=ordered(s[s.scope=='pooled'],MC,'source')
    fig,x=sub(2,3.7)
    for j,(field,title) in enumerate([('xy_ratio','A    Horizontal variance trace'),('d_ratio','B    Edge variance')]):
        ax=x[j]
        ax.axhline(1.,ls='--',color=GREY,lw=1.)
        bars(ax,np.arange(5),m[field],m[field+'_lo'],m[field+'_hi'],[BLUE,ORANGE][j],mark='os'[j],line=False)
        ax.set(xticks=range(5),xticklabels=['Pixel','Pose','Clock','Contact','All'],title=title,ylabel='MC / linear prediction',ylim=(min(.945,m[field+'_lo'].min()-.005),max(1.05,m[field+'_hi'].max()+.005)))
    figsave(fig,folder,'01_mc')

    fig,x=sub(2,3.7)
    for k,keys in enumerate([['Gaussian','Laplace','DevFixed','EuclideanCP','MahalanobisCP'],
                             ['RawEdge','LaplaceEdge','DevEdge','AbsoluteCP','EdgeCP']]):
        z=ordered(c[(c.domain=='ID')&(c.nominal==95)],keys)
        ax=x[k];ax.axhline(95.,ls='--',color=GREY,lw=1.2)
        for j,(_,u) in enumerate(z.iterrows()):
            lo,hi=('pipeline_coverage_lo','pipeline_coverage_hi') if j>=3 else ('conditional_lo','conditional_hi')
            bars(ax,[j],[100*u.coverage],[100*u[lo]],[100*u[hi]],COLORS[j],line=False)
        ax.set(xticks=np.arange(5),xticklabels=['Raw','Hessian','Dev','L2 CP' if k==0 else 'Abs CP','MD CP' if k==0 else 'Edge CP'],
               title=['A    First contact','B    Contact edge'][k],ylim=(92.7,97.2),ylabel='Test coverage (%)')
        ax.tick_params(axis='x',labelsize=9.)
    figsave(fig,folder,'02_id')

    fig,x=sub(2,3.7)
    for i,name in enumerate(['MahalanobisCP','EdgeCP']):
        z=rep[(rep.method==name)&(rep.t==95)]
        x[i].axhline(95.,ls='--',color=GREY,lw=1.)
        for j,(seed,u) in enumerate(z.groupby('seed')):
            v=np.array([wilson(a.hit,a.valid) for _,a in u.iterrows()])
            bars(x[i],1+u.repetition+.17*(j-1),100*u.coverage,100*v[:,0],100*v[:,1],COLORS[j],str(seed),'osD'[j],False)
        x[i].set(xticks=np.arange(1,13),xlabel='Additional independent pair',ylabel='Coverage (%)',title=['A    Position CP','B    Edge CP'][i])
        x[i].set_ylim(min(91.6,x[i].get_ylim()[0]-.25),max(98.55,x[i].get_ylim()[1]+1.3))
        x[i].legend(loc='upper center',ncol=3,fontsize=8,handletextpad=.25,frameon=False,columnspacing=.65)
    figsave(fig,folder,'03_pairs')
    fig,x=sub(h=4.0)
    z=c[c.nominal==95]
    x.axhline(95.,color=GREY,lw=1.,ls='--')
    for j,(method,name) in enumerate([('MahalanobisCP','Position'),('EdgeCP','Edge')]):
        bars95(x,z[z.method==method],list(DOMAIN),name,np.arange(14)+.17*(j-.5),COLORS[j],'os'[j],prefix='pipeline_coverage')
    x.set(xticks=np.arange(14),xticklabels=ENG,ylabel='Coverage on eligible cases (%)',ylim=(-3,104),xlim=(-.5,13.5))
    x.tick_params(axis='x',rotation=32,labelsize=9.5)
    x.legend(loc='lower left',ncol=2,frameon=False)
    for q in (0,3,8,11):x.axvline(q+.5,color='#b4c7c6',lw=.9)
    figsave(fig,folder,'04_shift')

    fig,x=sub(2,3.6)
    for j,domain in enumerate(['ID','S2_jump']):
        draw_risk(x[j],t/'curves',domain,True)
        x[j].set_title(['A    Same distribution','B    One-frame timestamp jump'][j])
    figsave(fig,folder,'05_risk')

    fig,x=sub(2,3.8)
    for i,domain in enumerate(['ID','S2_jump']):
        root=home/'records/sealed'/domain/'732601'
        with np.load(root/'predictions/Ours.sets.npz') as data, np.load(root/'scores/Ours.npz') as scores:
            # First eligible session, fixed ordering. Coordinates relative to estimate.
            idx=int(np.flatnonzero(data['eligible'])[0])
            q=-np.array([scores['x'][idx],scores['y'][idx]])
            for k in [95,90]:
                a,b=data['axes_mm_'+str(k)][idx]
                ell=Ellipse((0.,0.),2*a,2*b,angle=data['angle_deg'][idx],ec=BLUE if k==95 else GREEN,
                            fc='#e1f1fa' if k==95 else '#e9f6ef',lw=1.15,linestyle='-' if k==95 else '--',label=str(k)+'%')
                x[i].add_patch(ell)
            x[i].plot(0,0,'+',ms=8,color='#153239',mew=1.5,label='Estimate')
            x[i].plot(*q,'D',ms=5,color=ORANGE,label='Truth')
            l=max(1.3*data['axes_mm_95'][idx,0],1.1*np.max(np.abs(q)),15.)
            x[i].set(xlim=(-l,l),ylim=(-l,l),xlabel='Court normal (mm)',ylabel='Along baseline (mm)',
                     title=['A    Same distribution','B    Clock jump'][i])
            x[i].set_aspect('equal',adjustable='box')
            if not i:x[i].legend(loc='upper left',ncol=2,fontsize=7.4,frameon=False,handletextpad=.25,columnspacing=.5)
    figsave(fig,folder,'06_regions')
