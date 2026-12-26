"""Standalone inspection books for the dev and sealed case stores."""
from .book import *
DOMAIN={'ID':'同分布','S1_narrow':'窄机位','S1_three':'三目','S1_four':'四目','S2_long':'长曝光',
'S2_offset':'较大时差','S2_jitter':'时钟抖动','S2_jump':'时钟跳变','S2_joint':'时钟与曝光',
'S3_fast':'高速','S3_shallow':'浅角','S3_joint':'高速浅角','S4_material':'接触失配','S4_multiple':'多重偏移'}
ACT={'invalid':'未能给出有效结果','edge':'印记边缘误差最大','confident_wrong':'高置信自动误判'}
FIX={'clock':'真实曝光时刻','camera':'真实相机参数','centroid':'无噪像素质心','combined':'三项共同替换','incoming':'真实入射状态','none':'无有效对照'}


def history(folder,key,data):
    fig,x=sub(2,3.35)
    for k,(j,q) in enumerate(data.groupby('view')):
        t=q.time_from_touch_ms
        x[0].plot(t,q.warm_minus_true_ms,lw=1.1,ls='--',color=COLORS[k],alpha=.7)
        x[0].plot(t,q.fitted_minus_true_ms,lw=1.5,marker='osDv'[k],ms=3.,color=COLORS[k],label='Camera '+'ABCD'[k])
        x[1].plot(t,q.residual_px,lw=1.25,marker='osDv'[k],ms=3.6,color=COLORS[k])
    x[0].axhline(0,color=GREY,lw=.8)
    x[0].legend(loc='best',frameon=True,ncol=2,fontsize=8)
    for k in range(2):
        x[k].axvline(0,ls=':',color=GREY,lw=1.)
        x[k].set(xlabel='Time from first contact (ms)',ylabel=['Signed timing error (ms)','Reprojection error (px)'][k],
                 title=['A    Warm-up vs. fitted clock','B    Residual by frame'][k])
    figsave(fig,folder,key)


def make(run,stage,out=None):
    home=run/'phase3/cases'/stage
    info=parse(home/'complete.json')
    sealed=stage=='sealed'
    title='封存版' if sealed else '开发版'
    label='Sealed' if sealed else 'Dev'
    b=Book(run,out or home/'report','Phase3_'+label,'近线失败案例复查 · '+title,'CASE REVIEW　 /　 '+label.upper())
    z=read(home,'top15')
    counts=read(home,'counts')
    time=read(home,'timeline')
    rule='边缘分数的 95% 共形区间' if sealed else '边缘标准差的 1.96 倍区间'
    b.page('个案复查　 /　 '+title,'哪些球值得重新看一遍？')
    b.lead(f'本册涉及 {num(counts.n.sum())} 个独立会话，按三种标准各取前 15。另在同分布组内单独排名。去掉重复入选的球后，重放了 {info["distinct"]} 条轨迹。')
    b.tab(['设置','总数','无效','自动判罚','高置信误判'],
          [[DOMAIN[y.domain],num(y.n),int(y.invalid),num(y.automatic),int(y.confident_wrong)] for _,y in counts.iterrows()],
          'Case counts. No diagnostic is used for training.', ['Domain','Total','Invalid','Auto','Auto wrong'],0,True,
          [[y.domain,int(y.n),int(y.invalid),int(y.automatic),int(y.confident_wrong)] for _,y in counts.iterrows()])
    b.p(f'置信判罚用{rule}。无效样本按编号选取，边缘榜按绝对误差排列。高置信榜只收录自动判错的球，按预测距离绝对值除以区间半宽从高到低排列。并列时编号较小的排在前面。')
    b.box('这些球经过刻意筛选，不能据此估计实际发生概率。所有对照在封存预测后重算，只用于解释失败。'+('封存标签与排序均未提供给后续生成策略。' if sealed else '本册只读开发记录，未读取正式校准与测试标签。'))
    b.note('前后两册使用不同区间规则，不作排名高低对比。编号可直接连接同级目录的 top15.csv、timeline.csv 与记录文件。')
    for scope in ['full','ID']:
        for key in ACT:
            q=z[(z.ranking==key)&(z.scope==scope)].copy()
            if not len(q):continue
            lead='全部设置' if scope=='full' else '仅同分布'
            b.page(lead+'　 /　 '+title,ACT[key])
            invalid=key=='invalid'
            n=int(q.iloc[0].candidates)
            b.p(f'{lead}内符合该条件的球共有 {num(n)} 个，本页列出 {len(q)} 个。表中误差均指印记边缘的绝对误差，单位为 mm。NA 表示没有有效解。')
            rows=[]
            for _,y in q.iterrows():
                rows.append([int(y['rank']),str(int(y.id)),DOMAIN[y.domain],f(y.edge),f(y.clock),f(y.camera),f(y.centroid),f(y.combined)])
            b.tab(['序','会话编号','条件','原值','校时','标定','质心','三项'],rows,tight=True,em=0)
            b.h('怎样读重放结果')
            b.p('每列从原始观测单独出发。校时列给出真实曝光中点，标定列改用真实相机，质心列换成无噪质心并停用检测偏差修正。三项列同时替换这三项。保留原可见帧及触地模型。')
            vals=q.best_single.value_counts()
            b.p('单项替换中误差最小的结果分布为'+'、'.join(f'{FIX[k]} {int(v)} 球' for k,v in vals.items())+'。'
                +('原始估计无效时只能看能否恢复求解和恢复后的误差。' if invalid else '最小值可能仍高于原始误差，各个因素也可能互相影响。'))
            if key=='confident_wrong':
                first=q.iloc[0]
                b.box(f'第 1 例给出 {first.auto_call}，预测边缘为 {f(first.estimate)} mm，区间半宽 {f(first.half_width)} mm，实际为 {f(first.reference)} mm。置信比值 {f(first.confidence)} 仅用于排序。')
                if n<=4:
                    b.h('本组所有自动误判')
                    b.tab(['会话编号','预测（mm）','真实（mm）','半宽（mm）','判罚','置信比值'],
                      [[str(int(yy.id)),f(yy.estimate),f(yy.reference),f(yy.half_width),yy.auto_call,f(yy.confidence)] for _,yy in q.iterrows()])
                    b.p('此处列出了这一组中所有符合条件的个案。下一页起按编号展示逐帧细节。小样本只用于核对原因，不能作为稳定排序的证据。')
            else:b.note('逐球时间、速度、真实距离、输出状态和采用真实入射状态时的残余偏差见 top15.csv。')
    for scope in ['full','ID']:
        q=z[(z.ranking=='confident_wrong')&(z.scope==scope)]
        if not len(q):continue
        y=q.iloc[0]
        stream=time[time.id==y.id]
        key='timeline_'+scope
        history(b.figure_dir,key,stream)
        b.page('逐帧重放　 /　 '+str(int(y.id)),DOMAIN[y.domain]+'中的一次高置信误判')
        b.lead(f'系统判为 {y.auto_call}。真实边缘距离为 {f(y.reference)} mm，估计为 {f(y.estimate)} mm。首触时刻相对候选窗中心为 {f(y.first_ms,3)} ms。')
        b.fig(key,'竖虚线为真实首触。左图虚线是热身后的时间误差，实线是进一步校时后的误差。右图每个点表示一帧有效观测，缺测处断开。')
        b.tab(['重算条件','边缘误差（mm）','比原值变化（mm）'],[
          [name,f(y[k]),plus(y[k]-y.edge) if pd.notna(y[k]) else 'NA'] for k,name in FIX.items() if k!='none'],tight=True)
        b.p('最后一行只向公共印记模型输入真实首触位置与入射速度。即使像素、时间和相机都准确，真实接触过程和印记模型之间的差异仍会传到判罚。')
        b.box('原始记录可由下列路径复查。'+y.source+'。逐帧表中第一个机位记作 0。负的时间误差表示修正后的时标早于真实曝光。')
    b.write()


if __name__=='__main__':
    for stage in ['dev','sealed']:make(Path(sys.argv[1]),stage,Path(sys.argv[2])/stage if len(sys.argv)>2 else None)
