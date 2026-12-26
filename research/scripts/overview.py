"""Generate a reader's guide, linked source tables and a bookmarked dossier."""
from pathlib import Path
import sys,os,shutil,subprocess,argparse
from src.paper.book import (Book,pick,read,f,pct,num,ci,ci2,figsave,bars,sub,BLUE,ORANGE,GREEN,NAMES,ROOT,parse)
from studies.ledger import put,digest,check_idx
from studies.records import frozen
import numpy as np

def pdf_python():
    if os.getenv('PDF_PYTHON'):return os.environ['PDF_PYTHON']
    try:
        import pypdf
        return sys.executable
    except ImportError:
        runtime=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
        if runtime.is_file():return str(runtime)
        raise RuntimeError('Set PDF_PYTHON or install pypdf from requirements-research.txt')

def timing(b,table):
    fig,(a,v)=sub(2,h=3.1)
    for fps,c,k in zip([60,120,240],[BLUE,ORANGE,GREEN],['o','s','D']):
        d=table[table.fps==fps].sort_values('frames_B')
        for ax,col in [(a,'D_median'),(v,'Dn_median')]:
            bars(ax,d.frames_B,d[col],d[col+'_lo'],d[col+'_hi'],c,str(fps)+' fps',k)
    for ax,s in [(a,'Ground-plane distance'),(v,'Absolute baseline-normal shift')]:
        ax.set(title=s,xlabel='Camera B delay (frames)',ylabel='Median displacement (mm)',xticks=[0,.25,.5,1])
        ax.legend(frameon=False)
    figsave(fig,b.figure_dir,'01_delay')

def make(run,out,source_p1=None):
    old=run.with_name(run.name+'_p1')
    if (old/'verified.json').exists():source_p1=old/'report/Phase1.pdf'
    if source_p1:assert source_p1.exists() and source_p1.name=='Phase1.pdf'
    p0=parse(ROOT/'evidence/p0/12_board_geometry.json')
    historical=ROOT/'evidence/p1'
    p1=read(historical,'midterm')
    all1=read(historical,'main_all')
    p2,p3,p4=[run/('phase'+str(k)) for k in [2,3,4]]
    for x in [p2,p3,p4]:check_idx(x/'numerical_code.json')
    checks=[parse(x/'audit/verification.json') for x in [p2,p3,p4]]
    assert checks[0]['ok'] and all(x['verified'] for x in checks[1:])
    gate=parse(run/'admission/gate.json')
    assert all(gate[f'G{i}'] for i in [0,1,2,3,5]) and parse(p3/'g4.json')['G4']
    th=frozen(run)
    s=read(p2/'tables','summary')
    core=s[s.condition=='C_window_warm']
    o=pick(core,method='Ours')
    best=pick(core,method='B3matched')
    diff=pick(read(p2/'tables','paired'),condition='C_window_warm',reference='B3matched',treatment='Ours')
    q2=lambda cond,m='Ours':pick(s,condition=cond,method=m)
    c,w,wb=[read(p3/'tables',i) for i in ['coverage','policy','policy_bins']]
    q3=lambda domain='ID',m='EdgeCP',n=95:pick(c,domain=domain,method=m,nominal=n)
    policy=lambda k='cp',domain='ID':pick(w,policy=k,domain=domain)
    cp=policy();raw=policy('binary')
    close=pick(wb,domain='ID',bin='[0,5)',policy='cp')
    rep=read(p3/'rank_check','results')
    mc=read(p3/'mc','summary')
    mc=mc[mc.scope=='pooled']
    ratios=pick(mc,source='all')
    tags=parse(p4/'tables/statistics.json')['primary']
    arm4=read(p4/'tables','summary')
    prim=arm4[arm4.model.isin(tags.values())]
    q4=lambda arm,domain='Hard':pick(prim,arm=arm,domain=domain)
    pairs=read(p4/'tables','pairs')
    comparisons=pairs[pairs.primary&(pairs.treatment=='Targeted')&(pairs.reference=='Random')]
    hard=q4('Targeted')
    replays=pick(read(p4/'posthoc','summary'),domain='Hard',stage='all')
    failure=pick(read(p4/'posthoc','groups'),domain='Hard',narrow=1,offset=1)
    ue=parse(run/'handoff/ue_verified.json')
    manifest=parse(run/'docs/ue_hard_sample_manifest.json')
    b=Book(run,out,'EXPERIMENTS_REPORT','融合物理约束与不确定性估计的多目网球近线落点重建','实验总报告')
    def borrow(p,k,tag,caption):
        for ext in ['pdf','svg','png']:
            shutil.copyfile(p/'report/figures'/(k+'.'+ext),b.figure_dir/(tag+'.'+ext))
        b.fig(tag,caption)
    b.page('研究摘要　 /　 结论与边界','网球落在底线附近，哪些球能判？')
    b.note(b.title+'　·　基于多目视觉的网球电子裁判与智能分析系统')
    b.lead('网球第一次碰到地面时，相机可能刚好没有拍到那一刻。我们用碰地前后的观测估计落点，再看球印有没有碰线。最难的是，程序有时算得很有把握，结果却落在线的另一边。')
    b.h('01　估计落点')
    b.p(f'在 {num(o.n)} 个双机位合成会话中，把反弹前后连成一次触地事件后，球印边缘误差的第 95 百分位从 {f(best.edge_p95)} mm 降至 {f(o.edge_p95)} mm。两种方法用相同的同步信号，也都可以微调时间。强制判界内或界外时，误判率差的区间仍包含零。')
    b.h('02　给不确定的球留出复核机会')
    b.p(f'换一批 {num(cp.n)} 个球，程序按区间自动判了 {num(cp.auto)} 个，其中 {int(cp.wrong)} 个判错，还需要复核 {num(cp.manual)} 个。离线不足 5 mm 的一组中，自动判出的 {int(close.auto)} 个就错了 {int(close.wrong)} 个。整体误判率会掩盖最靠近线的风险。')
    b.h('03　决定下一批数据拍什么')
    b.p(f'固定重建方法，多生成容易出错的球，和等量随机追加相比没有观察到稳定改善。困难测试中，{int(hard.invalid)} 个无解球有 {int(failure.invalid)} 个同时遇到窄机位和较大的时钟偏差。先把两台相机的曝光时刻测清楚，能直接检验这个问题。')
    b.box('本报告评估的是给定候选时间窗内的单次触地。输入为合成像素观测，球印也来自物理假设。尚未完成真实相机采集、图像检测、整场比赛定位或电子司线设备认证。')
    b.note('合订版可用 PDF 书签直接跳转到各阶段和两册案例。每章保留原来的页码、图号及运行编号。')

    b.page('阶段 1　 /　 起点','相同的帧号能代表同一时刻吗？')
    a=pick(p1,fps=120,frames_B=1)
    co=pick(all1,score='main_120_1_3_known')
    b.lead(f'先用同一批 {num(a.n)} 个球，保持机位、球速和落点不变。让第二台相机晚拍，再按相同帧号配对。只使用触地前 100 ms，图像两轴的定位误差标准差各为 1 像素。')
    timing(b,p1)
    b.fig('01_delay','每个球计算两次，比较同步与错帧时两次估计的位置。短线为配对重抽得到的 95% 区间。')
    rr=[[int(z.fps),f(z.delay_ms),ci(z,'D_median'),f(z.Dn_median),f(z.xy_median)] for _,z in p1[p1.frames_B==1].iterrows()]
    b.tab(['帧率','晚一帧（ms）','水平偏移及区间（mm）','法向偏移','对真值误差'],rr,
          'One frame late. Median distances in mm.','fps|Delay (ms)|Shift [95% CI]|Normal|Absolute'.split('|'),em=1)
    b.p(f'以 120 fps 为例，两次估计相隔 {f(a.D_median)} mm。改用仿真真值作参照，错帧时的误差中位数为 {f(a.xy_median)} mm。给程序准确的曝光时刻后，同一批像素的误差中位数降到 {f(co.xy_median)} mm。')
    b.note(f'三列距离均为中位数，法向指垂直底线的方向。逐球绝对误差增量的中位数为 {f(a.delta_median)} mm，与两次位置相隔的距离不同。历史数据只用于复查，后续各阶段另取会话。')

    b.page('物理模型　 /　 输出定义','球心在界外，球印仍可能压线')
    b.lead('在底线的外边缘画一条零线。朝场外为正，朝场内为负。首次触地时球心正下方的点给出位置，球印靠近场内的一侧决定是否压线。')
    b.h('从像素到首次触地')
    b.p('把每台相机的曝光时间、镜头畸变和相机位置带入投影。用热身信号校正时间，再让非参考相机各自微调一个时差。飞行段受重力和平方阻力影响，半径为 33.5 mm 的球第一次降到球心离地一个半径时，记录时刻、球心投影和入射速度。')
    b.math('触地未知量　 tᵦ、(xᵦ, yᵦ)、v⁻、v⁺、各机位时差')
    b.h('从首触位置到球印边缘')
    b.p('在默认 4 ms 的接触过程中，球会压缩，还会沿地面移动。每一时刻取接触椭圆最靠场内的边缘，再取整段的最小有向距离 d。d ≤ 0 算界内，包括恰好相切的情形。主比较对所有算法使用同一个印记模型。')
    b.math('判界内　上界 ≤ 0　　　判界外　下界 > 0　　　其他情况　复核')
    b.p('用拖影方向、长度和可见程度给每条观测分配权重。触地附近的曝光可能同时拍到接触和飞行，因此对整段曝光积分。无解或无法给出有效区间时也留给人工。')
    b.box('接触时长、压缩和滑移目前靠设定。今后用独立近景相机测球印，才能比较模拟印记与真实接触面。本文借鉴电子司线的评估对象，未执行设备认证试验。')
    b.links([2,4])

    b.page('阶段 2　 /　 同球配对','把反弹前后的观测连在一起')
    b.lead('用同一组观测比较帧级三角化、分段拟合、异步因子图适配和联合触地优化。主要比较最后两种方法，它们使用相同的热身先验、校时自由度和公开观测。')
    borrow(p2,'01_primary','02_methods','左图为球印边缘的绝对误差，右图为球心投影的平面误差。P95 是按误差从小到大排列时的第 95 百分位。')
    keys=['B1raw','B1','B2','B3nominal','B3matched','Ours']
    rows=[]
    for key in keys:
        z=pick(core,method=key)
        rows.append([NAMES[key],num(z.valid),f(z.xy_median),f(z.xy_p95),f(z.edge_p95),f(z.time_mean,3),int(z.wrong)])
    b.tab(['方法','有效数','位置中位','位置 P95','边缘 P95','时间均值','错判'],rows,
          'Reconstruction in mm and absolute time error in ms.','Method|Valid|Median|P95|Edge P95|Time|Wrong'.split('|'),em=5,tight=True)
    b.p(f'距离以 mm 计，时间以 ms 计。联合优化减去 B3 + dt 的边缘 P95 差为 {ci(diff,"edge_p95_diff")} mm，误判率差为 {f(diff.error_rate_diff*100)} 个百分点，区间 [{f(diff.error_rate_diff_lo*100)}, {f(diff.error_rate_diff_hi*100)}]。')
    b.note('B3 为批处理适配，保留名义时钟和同热身可调时钟两版。完整对照、出射速度解码、分桶和无解数见阶段 2 与随附统计表。')
    b.links([0])

    b.page('阶段 2　 /　 误差预算','固定时差和突然错帧需要分开处理')
    a=read(p2/'tables','paired')
    levels=['F1_rotation_0.1','F1_center_10','F2_line_5','F3_residual_1','F4_joint_2','F5_bias_0.25','F6_cd_0.6','F7_contact_center_6']
    labels=['Rotation SD 0.1 deg','Camera center SD 10 mm','Line +5 mm','Clock +1 frame','Exposure 2 ms','Bias 25% of streak','Drag coefficient 0.60','Contact 6 ms']
    fig,ax=sub(h=3.25)
    ax.grid(axis='x');ax.grid(axis='y',visible=False)
    ax.axvline(0,color='#60767A',lw=.8)
    for i,k in enumerate(levels):
        z=pick(a,contrast='levels',treatment='Ours',condition=k)
        lo,hi=z.edge_p95_diff_lo,z.edge_p95_diff_hi
        ax.hlines(i,lo,hi,color=BLUE,lw=1.8)
        ax.plot(z.edge_p95_diff,i,'o',color=BLUE)
        ax.text(hi+.5,i,f(z.edge_p95_diff),va='center')
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Change in edge P95 relative to control (mm)',xlim=(-2,29),ylim=(7.6,-.7))
    figsave(fig,b.figure_dir,'03_budget')
    b.fig('03_budget','同一批球上每次只改变一项，横线为配对差的 95% 区间。前六项从零开始，阻力系数从 0.507 开始，接触时长从 4 ms 开始。各项不能相加。')
    rows=[]
    for cond,m,tag in [('F3_residual_1','NoClock','Fixed, no update'),('F3_residual_1','Ours','Fixed, estimated'),('F3_jump_1','Ours','Step, estimated')]:
        q=q2(cond,m)
        rows.append([tag,num(q.valid),f(q.normal_mean),ci(q,'edge_p95'),f(q.time_mean,3)])
    cn=[[k]+z[1:] for k,z in zip(['固定一帧，未微调','固定一帧，微调','中途跳一帧，微调'],rows)]
    b.tab(['时差及处理','有效数','法向均值','边缘 P95 及区间','时间均值'],cn,
          'Clock stress with time in ms and distances in mm.','Condition|Valid|Normal|Edge P95 [95% CI]|Time'.split('|'),em=1,engrows=rows)
    b.p('调整一个固定时间偏移量，可以补偿热身结束后两台相机之间的恒定时差。若在触地附近漏掉一帧，窗口前后需要两种校正量。这时同一个偏移量只能折中。')
    b.box('数值结果取自不同测试设计。阶段 1 用触地前的帧估计球心，阶段 2 同时用触地前后观测估计球印边缘。两章中的毫米数不能直接相减当作算法增益。')

    b.page('阶段 3　 /　 传播与校准','预测范围能盖住多少真实落点？')
    b.lead('对同一场次共享的相机和时钟误差，只给一次先验。这样增加帧数不会把固定标定偏差当作反复独立的噪声平均掉。')
    b.h('先检查一阶传播，再固定区间大小')
    b.p(f'用雅可比和分块消元求首触位置的二维协方差，另对球印边缘传播。对 {int(ratios.parents)} 个固定父球分五种噪声配置重新生成并完整拟合 {num(mc.n.sum())} 次。全噪声组中，边缘经验方差除以一阶方差为 {ci(ratios,"d_ratio",3)}。这组检查只支持所设局部扰动。')
    b.p('每个种子另取 2,000 个校准会话。位置使用马氏距离，边缘使用绝对误差除以自己的标准差，分别排序。95% 目标取第 1,901 个分数。二者共享独立的校准集，各自给出边际覆盖率。')
    en=[]
    for k in ['Gaussian','EuclideanCP','MahalanobisCP','EdgeCP']:
        z=q3('ID',k)
        en.append([k,num(z.hit),pct(z.coverage),pct(z.pipeline_coverage_lo if k.endswith('CP') else z.conditional_lo)+' - '+pct(z.pipeline_coverage_hi if k.endswith('CP') else z.conditional_hi),f(z.size_mean)])
    cn=[[k]+z[1:] for k,z in zip(['高斯椭圆','欧氏共形圆','马氏共形椭圆','边缘共形区间'],en)]
    b.tab(['95% 目标','命中','覆盖率','95% 区间','平均大小'],cn,
          'In-distribution coverage. Area in square mm or interval length in mm.','Set|Hit|Coverage|95% CI|Size'.split('|'),em=[2,3],engrows=en)
    b.note('以上各行共用 12,000 个测试会话。位置区域用面积（mm²），边缘区间用全宽（mm）。两种共形分数的统计区间同时包含校准与测试的抽样变化。')
    z1=pick(rep,method='MahalanobisCP',nominal=95)
    z2=pick(rep,method='EdgeCP',nominal=95)
    b.box(f'主测试中两种自适应区间都低于 95% 目标。事后另取 {int(z1.units)} 组独立校准与测试批次复查，平均覆盖率分别为 {pct(z1.coverage,3)} 和 {pct(z2.coverage,3)}。复查没有替换主结果，也没有用于调阈值。')
    b.links([1])

    b.page('阶段 3　 /　 三态判罚','复核多少球，可以少判错几次？')
    borrow(p3,'05_risk','04_review','横轴是所有球中自动判罚的比例，纵轴是自动判罚中判错的比例。强制判罚只有一个工作点，其余三种方法按置信程度逐步放宽。')
    en=[]
    for k in ['binary','fixed','sigma','cp']:
        z=policy(k)
        en.append([k,num(z.auto),num(z.manual),pct(z.coverage),int(z.wrong),pct(z.risk,3)])
    cn=[[k]+z[1:] for k,z in zip(['强制判罚','固定距离','原始不确定性','共形边缘区间'],en)]
    b.tab(['策略','自动','复核','自动比例','判错','自动误判率'],cn,
          'Frozen deployment points. Risk is conditional on automatic decisions.','Rule|Auto|Review|Auto rate|Wrong|Risk'.split('|'),em=3,engrows=en)
    b.p(f'共形策略把 {num(cp.manual)} 个球交给人工。保留下来的自动判罚中，误判率 {pct(cp.risk,3)}。若只看印记离线不足 5 mm 的 {num(close.n)} 个球，自动判罚的比例降到 {pct(close.coverage)}，自动误判率却升到 {pct(close.risk)}。')
    b.box('表中各策略自动判罚的比例不同，不能仅按最后一列排名。让三种可调策略处理相同比例的球，风险曲线相近。这里没有测量人工复核的正确率或耗时。')
    b.links([3])

    b.page('阶段 3　 /　 跨条件测试','为什么区间很窄，也会判错？')
    b.lead('保留原来的校准分数，只更换相机布置、曝光和时钟、入射速度或接触模型。下表给出四类变化中的代表条件。每个变化条件独立生成 3,000 个会话。')
    en=[]
    for k in ['ID','S1_narrow','S2_long','S2_offset','S2_jump','S3_fast','S4_material']:
        u=q3(k);v=q3(k,'MahalanobisCP');y=policy('cp',k)
        en.append([k,num(u.eligible),pct(v.coverage),pct(u.coverage),f(u.size_mean),pct(y.coverage),pct(y.risk)])
    cn=[[k]+z[1:] for k,z in zip(['同分布','窄机位','长曝光','固定大时差','时钟跳变','高速','接触参数失配'],en)]
    b.tab(['条件','有效数','位置覆盖','边缘覆盖','宽度 mm','自动率','自动误判'],cn,
          'Transfer of source quantiles under distribution changes.','Domain|Valid|XY|Edge|Width (mm)|Auto|Risk'.split('|'),em=[4,6],tight=True,engrows=en)
    b.h('一个时间偏移量无法表示一次突然的变化')
    b.p(f'时钟中途跳一帧时，边缘区间平均宽度为 {f(q3("S2_jump").size_mean)} mm，接近同分布的 {f(q3().size_mean)} mm。但只有 {pct(q3("S2_jump").coverage)} 的区间包含真实边缘。封存案例的跨域榜中，高置信自动误判的前 15 个球都来自带有时钟跳变的条件。')
    b.h('接触假设也会让区间失准')
    b.p('即使图像中的球心测得准确，触地时长、形变或滑移改变也能把真实球印推到区间外。单纯给所有区间套用同一个放大倍数，无法判断错在相机还是接触模型。')
    b.box('拍摄时先记录曝光起止、帧计数器和共同闪光，检查窗口内有没有中断，再进入重建。另设近景相机测接触时间与球印，两项都需要用实拍验证。')

    b.page('阶段 4　 /　 同等追加预算','多生成容易失败的球，有用吗？')
    b.lead('固定物理求解器，只用新增样本学习拖影方向和垂直方向的检测偏差与方差。每个种子使用 4,000 条基础轨迹，三个增强组各加 2,000 条。定向比例只由开发场次中的失败决定。')
    borrow(p4,'01_deltas','05_targeted','点为定向追加组减去各对照组的边缘 P95，单位 mm。短线是同一测试球配对的 95% 区间。负值有利于定向采样。')
    rr=[]
    for k in ['Base','Random','Stratified','Targeted']:
        u=q4(k,'Reference');v=q4(k)
        rr.append([k,num(u.valid),f(u.edge_p95,3),num(v.valid),f(v.edge_p95,3)])
    b.tab(['方式','同分布有效数','同分布 P95','困难集有效数','困难集 P95'],rr,
          'Edge P95 in mm on reference and hard distributions.','Arm|Ref. valid|Ref. P95|Hard valid|Hard P95'.split('|'),em=3,tight=True)
    b.p('同分布和困难集分别有 12,000 和 6,000 个球。两者均按阶段 4 的新混合分布生成，不能直接和阶段 2 的误差比较。')
    b.box('定向追加相对随机追加的 P95 差（mm），同分布为 '+ci(pick(comparisons,domain='Reference'),'edge_p95_diff',3)+'，困难集为 '+ci(pick(comparisons,domain='Hard'),'edge_p95_diff',3)+'。两组区间都跨过零。')

    b.page('阶段 4　 /　 无解球复查','在哪一步丢掉了这些球？')
    borrow(p4,'06_failures','06_failures','横轴依次改变两机间距和热身后的残余时差。只统计能否求解。下方的反事实检查只用于追查原因。')
    b.p(f'定向组的困难集有 {num(hard.invalid)} 个无解球。保留图像观测和相机参数，把时刻替换为仿真真值并固定时钟，关闭残余校时，{int(replays.time_recovered)} 个球重新得到落点。恢复样本的边缘 P95 仍有 {f(replays.time_edge_p95)} mm。')
    b.h('单独记录被筛掉的球')
    b.p('困难集上的误差分布只统计输出有效落点的球。把找不到落点的球也纳入总工作量后，自动判罚就有了上限。无解必须复核。无法达到的高自动率在原表标为 NA，不插值。')
    b.h('是否需要再加一个网络')
    b.p('在三个独立开发场次中检查有符号残差。控制标定、时间、接触和检测偏差后，没有观察到三个种子同向、各自 99% 区间均排除零且偏差都超过 1 mm 的情况。因此按登记规则没有训练额外残差网络。')
    b.box('当前证据支持优先排查时钟和初始化。真实检测器可能产生新的方向性偏差，仍需要独立图像和实拍场次检验。')

    b.page('实测准备　 /　 第一次采集','先拍标定板、同步信号和近景球印')
    b.lead('在把真实比赛视频接入之前，先做一个能把三种错误分开的短实验。每次拍摄同时保留原始时间戳、相机参数和独立参考。')
    board=read(run/'docs','board_projection')
    b.h('01　标定板能否在两个机位同时看清')
    small=board[board.mm==25];large=board[board.mm==200]
    b.p(f'在约 {f(p0["aim_distance_m"])} m 处，原来 25 mm 的格子正对相机时约占 {f(p0["frontoparallel_pitch_px"])} 像素。按拟定机位和姿态重新投影，最小值约 {f(small.min_pitch_px.min())} 像素。先试用 200 mm 格距、有效图案 2.0 m × 1.4 m 的平整标定板，模拟最小值约 {f(large.min_pitch_px.min())} 像素。')
    b.p('检查两机是否拍全边缘。拍不同距离和倾角，留出一组不参加求解的图像检查重投影误差，再用底线附近已知距离做独立核验。')
    b.h('02　两台相机是否记录了同一个时刻')
    b.p('优先共用触发。把共同闪光拍进两个画面，校验计数器和曝光中点，既查固定错位，也查中途掉帧。保存每次校正前后的毫秒差。另设近景高速参考，逐个标注首次接触、离地和印记边缘。')
    b.h('03　把难例送入渲染链路')
    b.p(f'渲染清单共 64 个条件组合。拟定向生成的 2,000 条中有 {int(round(2000*manifest["mixture_2000"][0])):,} 条落在距线不足 5 mm 的范围。先用每格一个镜头核对投影。已生成 {int(ue["cases"])} 条导出样例并在 Python 中核对 {num(ue["frames"])} 个相机帧，最大回投差 {ue["max_px"]:.2g} px。')
    b.box('这些数字来自几何计算和数据往返检查。尚未启动 UE 渲染，也没有把真实棋盘格或网球拍摄效果计入结果。机位参数、拍摄顺序和记录表见 docs 下的实拍清单。')

    b.page('审计与复现　 /　 证据位置','怎样查验一条结论')
    b.lead('各阶段按整条轨迹和独立会话划分。训练拟合可靠性映射，开发集选择参数，校准集只确定分位数，最后才用测试真值评分。每组对照保留独立编号、结果摘要和预测文件的校验值。')
    b.h('先查适用条件')
    m=read(run/'development','postmapping')
    b.p(f'匹配模型的理想夹具共检查 {num(gate["numerical_reads"])} 次结果，最大位置误差 {gate["max_mm"]:.3g} mm。有限曝光下加入可靠性映射后的最差值 {f(m.max_mm.max(),5)} mm。手写导数按 {int(gate["derivative_blocks"])} 组、{int(gate["steps"])} 个步长做中心差分检查。')
    b.p(f'原始直线插值 B1 raw 在 {int(gate["diagnostic_raw_fails"])} 组弯曲或非对齐物理轨迹上未达到 0.1 mm。它保留为诊断行。按预设修正路线加入时差和曲率补偿，正式 B1-C 通过共同夹具。')
    b.h('再查样本数与不确定性')
    b.p(f'三个种子分别为 732601、732602、732603。开发集测得的预算为每种子主组 {num(th["budget"]["core"])} 球。配对统计在种子内以会话为单位重抽 {num(th["budget"]["bootstrap"])} 次。区间未覆盖新相机、新场地或模型假设失效的风险。')
    b.tab(['要检查的内容','相对项目根目录或运行目录的路径'],[
        ['实验登记与冻结阈值','protocols/preanalysis.md · frozen_thresholds.yaml'],
        ['单元测试与准入','checks/ · admission/gate.json · phase3/g4.json'],
        ['逐条件统计与独立审计','phase2–4 各自的 tables/ 与 audit/'],
        ['开发和封存的失败球','phase3/cases/dev/ · phase3/cases/sealed/'],
        ['渲染与实拍','docs/ue_hard_sample_manifest.json · real_capture_checklist.md'],
        ['一键复现','python scripts/run_all_experiments.py']],tight=True)
    b.note('运行编号 '+run.name+'。合订本按原章节分页。研究问题、实现和统计口径见各阶段，详细数值见附表。追加的独立诊断与原主实验分开保存。')

    b.write()
    args=[pdf_python(),'-B',str(ROOT/'scripts/pdf_dossier.py'),'write',str(run),str(out)]
    if source_p1:args.append(str(source_p1))
    subprocess.run(args,check=True)
    print('Dossier created in',out)

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('run',type=Path);pa.add_argument('output',type=Path)
    pa.add_argument('--p1-report',type=Path)
    a=pa.parse_args();make(a.run,a.output,a.p1_report)
