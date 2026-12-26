"""Allocation and labelling-efficiency plots."""
from .book import *
from studies.p4design import REF,HARD,BITS
ARMS=['Base','Random','Stratified','Targeted','NoUpdate']
DOM4=['Reference','Hard','Anchor']
LAB4=['同分布','独立困难','原分布回归']
VS=['Reference','Hard']
COL=['#4A6371',ORANGE,GREEN,BLUE,PURPLE]


def diffplot(ax,z,names,legends):
    x=np.arange(len(names))
    q=ordered(z,names,'reference')
    ax.axhline(0,color='#56696b',lw=1.,ls='--')
    for i,(_,p) in enumerate(q.iterrows()):
        color=COLORS[i]
        pair=np.array([p.edge_p95_diff_lo,p.edge_p95_diff_hi])
        bars(ax,[i],[p.edge_p95_diff],[pair[0]],[pair[1]],color,mark='osv'[i],line=False)
    ax.set(xticks=x,xticklabels=legends,ylabel='Targeted minus control (mm)',xlim=(-.6,len(names)-.4))


def graphics(b,h,bc,pair,s,pol,mine,post,fr):
    root=b.figure_dir
    fig,x=sub(2,3.3)
    for i,k in enumerate(VS):
        q=pair[(pair.domain==k)&(pair.treatment=='Targeted')&pair.primary]
        diffplot(x[i],q,['Random','Stratified','Base'],['Random','Stratified','Base'])
        x[i].set(title=['A    Reference','B    Hard holdout'][i],ylim=(-.10,.10))
    figsave(fig,root,'01_deltas')

    fig,x=sub(h=3.6)
    pos=np.arange(6)
    T=np.array([[z.targeted for _,z in q.sort_values('h').iterrows()] for _,q in mine.groupby('seed')])@BITS
    for i,(arm,prob) in enumerate(zip(['Reference','Stratified','Targeted','Hard holdout'],[REF@BITS,np.full(6,.5),T.mean(0),HARD@BITS])):
        hpos=pos+(i-1.5)*.185
        x.bar(hpos,prob*100,color=COL[i],width=.17,label=arm)
        if i==2:
            x.vlines(hpos,T.min(0)*100,T.max(0)*100,color='#171d25',lw=1.0)
            for h1 in [T.min(0),T.max(0)]:x.plot(hpos,h1*100,'_',color='#171d25',ms=5)
    x.set(xticks=pos,xticklabels=['Near line','Fast','Long exp.','Clock offset','Occlusion','Narrow'],ylim=(0,110),ylabel='Challenging level probability (%)')
    x.legend(loc='upper left',frameon=False,ncol=4)
    figsave(fig,root,'02_mix')

    for schem,name in [('scaled','03_scaled'),('fixed','04_fixed')]:
        fig,x=sub(2,3.55)
        for j,k in enumerate(VS):
            q=bc[(bc.domain==k)&(bc.curve==schem)&(bc.comparison=='attempts')]
            for i,arm in enumerate(ARMS[:4]):
                v=q[q.method==arm].sort_values('base')
                bars(x[j],np.arange(len(v))+(i-1.5)*.054,v.edge_p95,v.edge_p95_lo,v.edge_p95_hi,COL[i],arm,'sDvo'[i])
            x[j].set(xticks=np.arange(4),xticklabels=['500','1,000','2,000','4,000'],xlabel='Base sessions per seed',
                    ylabel='Edge P95 (mm)',title=['A    Reference','B    Hard holdout'][j])
            ymin,ymax=x[j].get_ylim()
            x[j].set_ylim(ymin,ymax+.31*(ymax-ymin))
            x[j].legend(loc='upper center',ncol=2,frameon=False,handletextpad=.38,columnspacing=1.0,fontsize=8)
        figsave(fig,root,name)

    fig,x=sub(2,3.5)
    for j,k in enumerate(VS):
        for i,arm in enumerate(ARMS[:4]):
            v=pick(pol,domain=k,arm=arm,policy='cp')
            bars(x[j],[i],[100*v.coverage],[100*v.coverage_lo],[100*v.coverage_hi],COL[i],line=False)
        x[j].set(xticks=np.arange(4),xticklabels=['Base','Random','Stratified','Targeted'],ylabel='Auto fraction (%)',
                 title=['A    Reference','B    Hard holdout'][j],xlim=(-.45,3.45))
    figsave(fig,root,'05_auto')

    fig,x=sub(h=3.4)
    for j,k in enumerate(VS):
        v=post[post.domain==k].sort_values(['narrow','offset'])
        bars(x,np.arange(4)+.075*(j-.5),100*v.invalid_rate,100*v.invalid_lo,100*v.invalid_hi,COLORS[j],k,'os'[j],False)
    x.set(xticks=range(4),xticklabels=['12 m / small','12 m / large','1 m / small','1 m / large'],ylabel='Solver failures (%)',
          xlabel='Pair separation / residual clock offset',ylim=(-1.2,32),xlim=(-.45,3.55))
    x.legend(loc='upper left',frameon=False,ncol=2)
    figsave(fig,root,'06_failures')

    fig,x=sub(h=3.35)
    v=fr[(fr.condition=='controlled')&(fr.group=='all')]
    for i,ax in enumerate(['signed_normal','incoming_direction']):
        q=v[v.axis==ax]
        bars(x,np.arange(3)+.084*(i-.5),q['mean'],q.lo,q.hi,COLORS[i],
             ['Baseline normal','Incoming heading'][i],['o','s'][i],False)
    x.axhline(0,color=GREY,lw=1)
    for a in [-1,1]:x.axhline(a,color=PURPLE,ls='--',lw=1.1)
    x.set(xticks=np.arange(3),xticklabels=list(map(str,q.seed)),ylabel='Signed first-touch bias (mm)',xlabel='Independent seed',ylim=(-1.25,1.75),xlim=(-.4,2.4))
    x.legend(loc='upper center',frameon=False,ncol=2)
    figsave(fig,root,'07_gate')
