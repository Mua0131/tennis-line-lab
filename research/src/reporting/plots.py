"""Publication figures generated entirely from the frozen numerical tables."""
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BLUE,ORANGE,GREEN,PURPLE,INK = '#006DA8','#C85010','#007F64','#805593','#18323D'
RATES = (60,120,240)
COLORS = (BLUE,ORANGE,GREEN,PURPLE)
MARKERS = ('o','s','^','D')
METHODS = [('index','Moved / index'),('known','Moved / known time'),('tag','Fixed / wrong tag')]
STYLE = {'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
         'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'tennis-p1-v1','axes.edgecolor':'#81959F',
         'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,
         'axes.spines.right':False,'axes.linewidth':.7,'axes.titleweight':'bold','axes.titlelocation':'left',
         'axes.titlepad':9,'axes.titlesize':10.5,'legend.fontsize':8.7,'legend.frameon':False,
         'axes.axisbelow':True,'grid.linewidth':.62,'grid.color':'#D5E0E3','legend.handlelength':2.1,
         'mathtext.fontset':'dejavusans','figure.facecolor':'white','savefig.facecolor':'white'}


def finish(fig,path,stem,log):
    for ext in ('png','svg','pdf'):
        meta = {'pdf':{'CreationDate':None},'svg':{'Date':None},'png':{}}[ext]
        fig.savefig(path/(stem+'.'+ext),dpi=300,metadata=meta)
    log[stem] = dict(inches=fig.get_size_inches().tolist(),panels=len(fig.axes),dpi=300)
    plt.close(fig)


def axes(ax,title,ylabel,xlabel,ticks,labels=None,zero=True):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(ticks,labels if labels is not None else ticks)
    ax.grid(axis='y')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    if zero:
        ax.set_ylim(bottom=0.)
    ax.margins(x=.055)


def curve(ax,x,rows,col,label,style=0,ls='-',ci=True):
    color,marker = COLORS[style],MARKERS[style]
    values = rows[col].to_numpy()
    ax.plot(x,values,color=color,lw=1.65,marker=marker,ls=ls,ms=5.3,mec='white',mew=.65,label=label,zorder=4)
    if ci:
        low,high = rows[col+'_lo'].to_numpy(),rows[col+'_hi'].to_numpy()
        ax.vlines(x,low,high,color=color,lw=1.,zorder=5)
        ax.plot(x,low,'_',ms=6.,mew=1.,color=color,zorder=5)
        ax.plot(x,high,'_',ms=6.,mew=1.,color=color,zorder=5)
        ax.fill_between(x,low,high,color=color,alpha=.09,lw=0,zorder=1)


def part(df,rate,panel='main',sigma=1,method='index'):
    s = df[(df.fps==rate)&(df.panel==panel)&(df.sigma_px==sigma)&(df.method==method)]
    assert len(s)==4
    return s.sort_values('slot')


def legend(fig,ax,cols=3):
    handles,names = ax.get_legend_handles_labels()
    fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.994),ncol=cols,columnspacing=2.8)


def timing(df,path,log):
    fig,axs = plt.subplots(1,3,figsize=(10.8,3.87))
    specs = [('D_median','(a)  Horizontal displacement','Median displacement (mm)'),
             ('Dn_median','(b)  Baseline-normal displacement','Median absolute shift (mm)'),
             ('delta_median','(c)  Error change vs. sync','Median paired change (mm)')]
    for ax,(col,title,label) in zip(axs,specs):
        for i,fps in enumerate(RATES):
            s = part(df,fps)
            curve(ax,s.frames_B.to_numpy(),s,col,str(fps)+' fps',i,('-','--','-.')[i])
        axes(ax,title,label,'B exposure delay (frames)',[0,.25,.5,1],['0','0.25','0.5','1'])
    legend(fig,axs[0])
    fig.subplots_adjust(left=.068,right=.986,top=.78,bottom=.155,wspace=.32)
    finish(fig,path,'01_displacement',log)


def clocks(df,path,log):
    fig,axs = plt.subplots(2,3,figsize=(10.8,6.3),sharey='row')
    for y,noise in enumerate([0,1]):
        for x,fps in enumerate(RATES):
            ax = axs[y,x]
            for i,(mode,name) in enumerate(METHODS):
                s = part(df,fps,sigma=noise,method=mode)
                curve(ax,s.frames_B.to_numpy(),s,'xy_median',name,i,('-','--',':')[i])
            axes(ax,f'({chr(97+3*y+x)})  {fps} fps, '+r'$\sigma$'+f' = {noise} px',
                 'Median horizontal error (mm)' if x==0 else '','Timing offset (frames)' if y else '',
                 [0,.25,.5,1],['0','0.25','0.5','1'],zero=False)
    for row in axs:
        row[0].set_ylim(bottom=-3)
    legend(fig,axs[0,0])
    fig.subplots_adjust(left=.072,right=.985,top=.86,bottom=.085,hspace=.36,wspace=.125)
    finish(fig,path,'02_clock_controls',log)


def bins(ds,path,log):
    df = ds[(ds.panel=='main')&(ds.sigma_px==1)&(ds['repeat']=='pooled')&
            (ds.target=='swept')&(ds.bin_mm!='all')]
    fig,axs = plt.subplots(1,3,figsize=(10.8,4.03),sharey=True)
    chosen = [('index',0,'Sync'),('index',3,'Moved / index'),('known',3,'Moved / known time')]
    labs = ['<5','5–20','20–50','50–100','>100']
    for h,fps in enumerate(RATES):
        ax = axs[h]
        for j,(method,slot,label) in enumerate(chosen):
            s = df[(df.method==method)&(df.fps==fps)&(df.slot==slot)]
            assert list(s.bin_mm)==['[0,5)','[5,20)','[20,50]','(50,100]','(100,inf)']
            x = np.arange(5)+(j-1)*.20
            y = s.error_pct.to_numpy()
            ax.errorbar(x,y,yerr=np.maximum(0.,np.stack([y-s.wilson_low_pct,s.wilson_high_pct-y])),
                        fmt=MARKERS[j],color=COLORS[j],mec='white',mew=.7,ms=6.,capsize=3,lw=1.1,label=label)
        axes(ax,f'({chr(97+h)})  {fps} fps','Incorrect calls (%)' if h==0 else '',
             'True edge distance, absolute (mm)',range(5),labs,False)
        ax.tick_params(axis='x',labelsize=7.7)
        ax.set_xlim(-.55,4.55)
    axs[0].set_ylim(-1,min(101,max(60,np.ceil(df.wilson_high_pct.max()/10)*10+2)))
    legend(fig,axs[0])
    fig.subplots_adjust(left=.062,right=.986,top=.785,bottom=.165,wspace=.12)
    finish(fig,path,'04_near_line',log)


def sensitivity(df,path,log):
    fig,axs = plt.subplots(2,2,figsize=(9.85,6.65))
    for j,fps in enumerate(RATES):
        a = part(df,fps,panel='negative')
        b = part(df,fps)
        s = pd.concat([a.iloc[:0:-1],b],ignore_index=True)
        curve(axs[0,0],s.frames_B.to_numpy(),s,'D_median',str(fps)+' fps',j,('-','--','-.')[j])
        s = part(df,fps,panel='milliseconds')
        curve(axs[0,1],s.delay_ms.to_numpy(),s,'D_median',str(fps)+' fps',j,('-','--','-.')[j])
        for ax,panels,mode in [(axs[1,0],('main','eight'),'index'),(axs[1,1],('main','drag'),'known')]:
            for k,panel in enumerate(panels):
                row = part(df,fps,panel=panel,method=mode,sigma=0 if mode=='known' else 1).iloc[3]
                u = j+(k-.5)*.24
                key = 'xy_median'
                ax.vlines(u,row[key+'_lo'],row[key+'_hi'],color=COLORS[k],lw=1.4)
                ax.plot([u,u],[row[key+'_lo'],row[key+'_hi']],'_',color=COLORS[k],mew=1.3,ms=10)
                lbl = ['100 ms','8 frames'] if mode=='index' else ['Gravity','With drag']
                ax.plot(u,row[key],MARKERS[k],color=COLORS[k],ms=7,mec='white',label=lbl[k] if j==0 else None)
    axes(axs[0,0],'(a)  Direction of exposure delay','Median displacement (mm)','Signed offset (frames)',
         [-1,-.5,0,.5,1],['−1','−0.5','0','0.5','1'])
    axes(axs[0,1],'(b)  Equal delays in milliseconds','Median displacement (mm)','B exposure delay (ms)',[0,2,4,8])
    for ax,title in zip(axs[1],['(c)  Window size, one frame ignored','(d)  Known times, noise-free, one frame']):
        axes(ax,title,'Median horizontal error (mm)','Frame rate (fps)',range(3),[str(f) for f in RATES])
        ax.legend(loc='upper right',ncol=2,columnspacing=.5,handletextpad=.1)
        ax.set_xlim(-.45,2.45)
        ax.set_ylim(-.035*ax.get_ylim()[1],ax.get_ylim()[1]*1.26)
    legend(fig,axs[0,0])
    fig.subplots_adjust(left=.084,right=.982,top=.88,bottom=.085,hspace=.52,wspace=.24)
    finish(fig,path,'05_sensitivity',log)


def plot_all(data,ds,path,example):
    log = {}
    path.mkdir()
    with mpl.rc_context(STYLE):
        timing(data,path,log)
        clocks(data,path,log)
        bins(ds,path,log)
        sensitivity(data,path,log)
        contact(example,path,log)
        sensor(example,path,log)
    return log


def contact(example,path,log):
    import json
    tr = pd.read_parquet(example/'private/trajectory.parquet')
    ref = json.loads((example/'private/truth.json').read_text(encoding='utf-8'))['event']
    sub = tr[tr.branch=='contact']
    track = np.stack(sub.p_m)*1000
    patch = np.stack(sub.patch_center_m)*1000
    shape = np.stack(sub.L_rowmajor_m).reshape(-1,2,2)*1000
    yy = track[0,1]
    phi = np.linspace(0,2*np.pi,160)
    circle = np.stack([np.cos(phi),np.sin(phi)])
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,3.8),gridspec_kw={'width_ratios':[1.15,1]})
    a.axvspan(-50,0,color='#E6EBEF',lw=0)
    a.axvline(0.,color=ORANGE,lw=1.3,ls='--')
    for j in range(1,len(sub)-1):
        x,y = shape[j]@circle+patch[j,:,None]
        a.fill(x,y-yy,facecolor=BLUE,alpha=.048,edgecolor='none')
        if j%4==1:
            a.plot(x,y-yy,color=BLUE,alpha=.77,lw=.65)
    a.plot(track[:,0],track[:,1]-yy,color=INK,lw=1.3,ls='--')
    a.scatter(track[[0,-1],0],track[[0,-1],1]-yy,c=[GREEN,ORANGE],edgecolor='white',s=36,zorder=4)
    a.annotate('First touch',(track[0,0],0),xytext=(-39,-19),arrowprops={'arrowstyle':'-','lw':.75},ha='center',fontsize=8)
    a.annotate('Release',(track[-1,0],track[-1,1]-yy),xytext=(32,34),arrowprops={'arrowstyle':'-','lw':.75},ha='center',fontsize=8)
    a.text(-48,33,'Line paint',ha='left',color='#5A6972',fontsize=8.5)
    a.text(2,-20,'Outside',ha='left',color=ORANGE,fontsize=8.5)
    a.set_aspect('equal',adjustable='box')
    a.set_ylim(-24,39)
    a.set_xlim(-53,47)
    a.set_title('(a)  Swept contact region, top view')
    a.set_xlabel('Normal coordinate x (mm)')
    a.set_ylabel('Along-line offset (mm)')
    t = (sub.time_s.to_numpy()-ref['contact_s'])*1000
    extent = np.linalg.norm(shape[:,0,:],axis=1)
    b.axhline(0.,lw=.9,color=ORANGE,ls='--')
    b.plot(t,track[:,0],lw=1.8,color=INK,label='Center projection')
    b.fill_between(t,patch[:,0]-extent,patch[:,0]+extent,color=BLUE,alpha=.16,label='Contact extent')
    b.plot(t,patch[:,0]-extent,lw=1.3,color=BLUE)
    b.scatter((ref['edge_at_s']-ref['contact_s'])*1000,ref['edge_m']*1000,marker='D',s=32,
              edgecolor='white',zorder=3,c=GREEN,label='Inside-most point')
    b.set_ylim(-52,52)
    b.set_xlim(-.07,t[-1]+.07)
    b.grid(axis='y')
    b.set_title('(b)  Contact extent normal to the line')
    b.set_xlabel('Time since first touch (ms)')
    b.set_ylabel('Normal coordinate x (mm)')
    b.legend(loc='upper left',fontsize=8)
    fig.subplots_adjust(left=.068,right=.986,top=.87,bottom=.17,wspace=.24)
    finish(fig,path,'03_contact',log)


def sensor(example,path,log):
    import json
    f = pd.read_parquet(example/'public/frames.parquet')
    d = pd.read_parquet(example/'public/observations.parquet')
    truth = json.loads((example/'private/truth.json').read_text(encoding='utf-8'))
    frame = pd.DataFrame(truth['actual'])
    merged = f.merge(d,on=['session_id','camera_id','frame_id'],how='left',validate='1:1')
    fig,(a,b) = plt.subplots(2,1,figsize=(10.55,4.95),sharex=True,gridspec_kw={'height_ratios':[1.25,1.]})
    for i,key in enumerate('ABCD'):
        rows = merged[merged.camera_id==key]
        timeline = frame[frame.camera_id==key]
        nominal = rows.nominal_mid_s.to_numpy()*1000
        offset = timeline.true_exposure_mid_s.to_numpy()*1000-nominal
        a.plot(nominal,offset,lw=1.1,c=COLORS[i],marker=MARKERS[i],mec='white',mew=.55,ms=4.3,label='Camera '+key)
        for state,marker,color in [('visible','o',GREEN),('occluded','X',ORANGE),('missed','^',BLUE),('dropped','s',PURPLE)]:
            idx = timeline.status.to_numpy()==state
            b.scatter(nominal[idx],np.full(idx.sum(),3-i),s=40 if state!='visible' else 19,marker=marker,color=color,
                      edgecolors='white',lw=.5,label=state.title() if i==0 else None,zorder=3)
    a.set_title('(a)  Physical exposure midpoint minus nominal time')
    a.set_ylabel('Offset (ms)')
    a.grid(axis='y')
    a.legend(ncol=4,bbox_to_anchor=(.5,1.39),loc='upper center')
    a.set_ylim(-.9,2.12)
    b.set_title('(b)  Frame and detection status from the private sensor log')
    b.set_yticks([0,1,2,3],['D','C','B','A'])
    b.set_ylim(-.45,3.45)
    b.set_ylabel('Camera')
    b.set_xticks(np.arange(-100,101,25))
    b.set_xlim(-109,109)
    b.grid(axis='y')
    b.set_xlabel('Nominal mid-exposure time (ms)')
    handles = [mpl.lines.Line2D([],[],color=c,marker=m,ls='none',ms=5.4,label=k) for k,m,c in [
               ('Detected','o',GREEN),('Occluded','X',ORANGE),('Missed','^',BLUE),('Dropped','s',PURPLE)]]
    b.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.38))
    for ax in (a,b):
        ax.axhline(0.,color=INK,lw=.6,zorder=0,alpha=.2)
        ax.axvspan(truth['event']['contact_s']*1000,truth['event']['release_s']*1000,color='#E8DDC2',alpha=.65,zorder=-1)
    fig.subplots_adjust(left=.075,right=.985,top=.82,bottom=.205,hspace=.38)
    finish(fig,path,'06_sensor',log)
