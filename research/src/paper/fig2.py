"""Phase 2 plots; no hard-coded results."""
from .book import *

def graphics(folder,s,p,a,d):
    main=s[s.condition=='C_window_warm']
    ours=s[s.method=='Ours']
    fig,ax=sub(2,3.48)
    keys=['B3nominal','B3fixed','B3matched','Ours']
    labels=['B3 raw','B3 fixed','B3 + dt','Ours']
    for i,(field_,y,yl) in enumerate([('edge_p95','A    Contact boundary error','95th percentile (mm)'),
                                      ('xy_p95','B    First contact location','95th percentile (mm)')]):
        z=ordered(main,keys)
        for j,(_,r) in enumerate(z.iterrows()):
            c=[GREY,PURPLE,ORANGE,BLUE][j]
            ax[i].bar(j,r[field_],color=c,alpha=.88,width=.62)
            ax[i].errorbar(j,r[field_],yerr=[[r[field_]-r[field_+'_lo']],[r[field_+'_hi']-r[field_]]],
                   color='#0A2B37',fmt='none',capsize=4,lw=1.1)
            ax[i].text(j,r[field_+'_hi']+.55,f(r[field_]),ha='center',fontsize=10)
        ax[i].set(xticks=range(4),xticklabels=labels,ylabel=yl,ylim=(0,1.2*z[field_+'_hi'].max()),title=y)
    figsave(fig,folder,'01_primary')
    fig,x=sub(h=3.5)
    z=d[(d.condition=='C_window_warm')&(d.decoder=='common')&~d.bin.isin(['all','tangent'])]
    for j,k in enumerate(['B1','B2','B3matched','Ours']):
        u=z[z.method==k]
        bars(x,np.arange(5)+(j-1.5)*.082,100*u.wrong_rate,100*u.wrong_lo,100*u.wrong_hi,
             [GREY,PURPLE,ORANGE,BLUE][j],NAMES[k],['s','v','D','o'][j],False)
    x.set(xticks=range(5),xticklabels=['[0, 5)','[5, 20)','[20, 50]','(50, 100]','(100, 150]'],ylim=(-2,52),
          xlabel='Absolute reference edge distance (mm)',ylabel='Wrong calls among valid estimates (%)')
    x.legend(ncol=4,loc='upper right',frameon=False)
    figsave(fig,folder,'02_calls')
    fig,x=sub(2,3.65)
    for j,k in enumerate(['base12','base1','base0.25']):
        z=ours[(ours.group=='V')&(ours.series==k)]
        bars(x[0],z.view_count+.04*(j-1),z.edge_p95,z.edge_p95_lo,z.edge_p95_hi,COLORS[j],k[4:]+' m',['o','s','D'][j])
    x[0].set(xticks=[2,3,4],xlabel='Cameras in fit',ylabel='Edge P95 (mm)',title='A    First-pair separation',ylim=(6,18))
    x[0].legend(ncol=3,loc='upper center',frameon=False)
    for j,name in enumerate(['Ours','NoClock']):
        z=s[(s.method==name)&(s.series=='residual')].copy()
        z['x0']=z.level.astype(float)
        z.sort_values('x0',inplace=True)
        bars(x[1],z.x0,z.edge_p95,z.edge_p95_lo,z.edge_p95_hi,COLORS[j],['Clock updated','Clock held'][j],['o','s'][j])
    x[1].set(xticks=[-1,-.5,0,.5,1],xlabel='Residual offset after warm-up (frames)',ylabel='Edge P95 (mm)',title='B    Constant offset at 120 fps')
    x[1].legend(loc='upper center',frameon=False)
    figsave(fig,folder,'03_geometry')
    fig,x=sub(2,3.65)
    for j,(v,leg) in enumerate([('gap0','Camera A'),('gap1','Camera B'),('both','Both')]):
        z=ours[ours.series==v]
        bars(x[0],z.level.astype(float)+.65*(j-1),z.edge_p95,z.edge_p95_lo,z.edge_p95_hi,COLORS[j],leg,['o','s','D'][j])
    x[0].set(xticks=[0,8,16,32,64],xlabel='Gap centered on first contact (ms)',ylabel='Edge P95 (mm)',title='A    Continuous occlusion')
    x[0].legend(loc='upper left',frameon=False)
    for j,(v,leg) in enumerate([('Ours','Huber'),('NoRobust','Quadratic')]):
        z=s[(s.method==v)&(s.series=='outlier')]
        bars(x[1],100*z.level.astype(float)+.04*(j-.5),z.edge_p95,z.edge_p95_lo,z.edge_p95_hi,COLORS[j],leg,['o','s'][j])
    x[1].set(xticks=[0,1,5],xlabel='Injected outlier rate (%)',ylabel='Edge P95 (mm)',title='B    Gross localization errors')
    x[1].legend(loc='upper left',frameon=False)
    figsave(fig,folder,'04_occlusion')
    fig,x=sub(h=3.35)
    t=p[(p.contrast=='levels')&(p.treatment=='Ours')]
    keys=['F1_rotation_0.1','F1_center_10','F2_line_5','F3_residual_1','F4_joint_2','F5_bias_0.25','F6_cd_0.6','F7_contact_center_6']
    labels=['Rot.','Center','Line','Clock','Exposure','Bias','Drag','Contact']
    z=ordered(t,keys,'condition')
    x.axhline(0,color=GREY,lw=.9)
    for j,(_,r) in enumerate(z.iterrows()):
        c=ORANGE if r.edge_p95_diff_lo>0 else BLUE
        x.vlines(j,r.edge_p95_diff_lo,r.edge_p95_diff_hi,color=c,lw=1.6)
        x.plot(j,r.edge_p95_diff,marker='o',color=c)
        x.text(j,r.edge_p95_diff_hi+1,plus(r.edge_p95_diff,1),ha='center',fontsize=10)
    x.set(xticks=range(len(z)),xticklabels=labels,ylim=(min(-3,z.edge_p95_diff_lo.min()-2),z.edge_p95_diff_hi.max()+5),
          ylabel='Change in edge P95 (mm)',xlabel='One-factor changes (levels in table below)')
    figsave(fig,folder,'05_budget')
    fig,x=sub(2,3.3)
    for j,v in enumerate(['0','1']):
        z=ordered(s[s.group=='A'],['A'+v+k for k in ['00','01','10','11']])
        bars(x[j],np.arange(4),z.edge_p95,z.edge_p95_lo,z.edge_p95_hi,COLORS[j],line=False)
        x[j].set(xticks=range(4),xticklabels=['Off / Iso','Off / Dir','On / Iso','On / Dir'],xlabel='Clock update / weighting',
                 title=['A    Separate trajectories','B    Joint event'][j],ylabel='Edge P95 (mm)')
    figsave(fig,folder,'06_ablation')
