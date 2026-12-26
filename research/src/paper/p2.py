"""Phase 2 report / no inputs from P3/P4."""
from .book import *
from .fig2 import graphics
from .appendix import supplement,error_rows
from studies.records import frozen

def make(run,out):
    home=run/'phase2'
    t=home/'tables'
    audit=parse(home/'audit/verification.json')
    assert audit['ok']
    cfg=frozen(run)
    s,p,a,d,i,v,j,x=[read(t,k) for k in ('summary','paired','ablation','decisions','interactions','velocity_decoder','paired_by_seed','anomalies')]
    b=Book(run,out,'Phase2','底线近线球的触地重建与误差来源','PHASE 2')
    graphics(b.figure_dir,s,p,a,d)
    main='C_window_warm'
    core=s[s.condition==main]
    c=pick(core,method='Ours')
    r=pick(core,method='B3matched')
    u=pick(p,condition=main,reference='B3matched',treatment='Ours')
    our=s[s.method=='Ours']
    g=parse(run/'admission/gate.json')
    m=read(run/'development','postmapping')
    b.page('P2-C　 /　 主终点','双机位能把落点估到多准？')
    b.lead(f'对同一批 {num(c.n)} 个模拟近线球，联合优化的印记边缘误差 P95 为 {f(c.edge_p95)} mm。同样读取热身信号、允许校时的 B3 适配版为 {f(r.edge_p95)} mm。')
    b.fig('01_primary','左图看印记边缘，右图看球心投影。误差棒为按种子分层、按独立会话重抽的 95% 区间。')
    b.h('两种方法在同一个球上比较')
    b.p(f'以联合优化减去可调时的 B3，共同有效 {num(u.both_valid)} 球。边缘绝对误差的 P95 差为 {ci(u,"edge_p95_diff")} mm。平均误差差为 {ci(u,"edge_mean_diff")} mm，逐球绝对误差之差的中位数为 {f(u.edge_paired_median)} mm。')
    w=j[(j.condition==main)&(j.reference=='B3matched')&(j.treatment=='Ours')]
    b.tab(['随机种子','共同有效','P95 差及 95% 区间（mm）','平均差（mm）'],
          [[z.seed,num(z.both_valid),ci(z,'edge_p95_diff'),f(z.edge_mean_diff)] for _,z in w.iterrows()],
          'Joint solver minus clock-matched B3 by independent seed.','Seed Valid P95-difference-mm Mean-mm'.split())
    b.box(f'强制判罚时，两者分别判错 {int(c.wrong)} 和 {int(r.wrong)} 球。误判率差 {f(100*u.error_rate_diff)} 个百分点，95% 区间 [{f(100*u.error_rate_diff_lo)}, {f(100*u.error_rate_diff_hi)}]。当前数据不足以确认二元判罚同步改善。')
    b.note('每个会话只含一个目标球。评测给定底线局部候选窗，所有精度和判罚结果均来自仿真。')

    b.page('问题定义　 /　 物理与观测','一次触地，两个位置量')
    b.lead('球心第一次降到一个半径高时，记下它在地面的投影。判定压线还要沿整个接触过程检查球印有没有碰到底线外缘。')
    b.h('从首触到离地')
    b.p('原点取在底线外缘中点，x 轴垂直底线朝场外，y 轴沿线，z 轴向上。时间以候选窗中心为零。首触球心为 (x, y, R)，R = 33.5 mm。两段飞行均含重力和与速率平方成正比的阻力。')
    b.math('ṗ = v　　v̇ = (0, 0, −g) − ρ Cᴅ πR² ‖v‖ v / (2m)')
    b.p('用 4 ms 的接触段连接入射和出射状态。以 s 表示已过接触时间的比例，x 方向按速度线性过渡积分，竖直方向用端点高度和速度约束。局部压缩量 δ 产生瞬时接触半径。')
    b.math('d = min (0 ≤ s ≤ 1) { x(s) + 滑移(s) − κ √[δ(s) (2R − δ(s))] }')
    b.p('d 是各瞬间印记向场内延伸最远的边缘到线的有向距离。d ≤ 0 算界内，相切算压线。κ 表示法向尺度。默认 κ = 1，额外滑移为零。它是待实测的简化模型，不能代替独立拍摄的真实球印。')
    b.h('相机看到的是一段曝光')
    b.p('每帧在公开时间上加热身修正与待估偏移，再按曝光长度计算像素质心。跨过触地或离地的帧分段积分。镜头畸变在投影内处理。由拖影长短、方向和可见度得到偏差及两个方向的方差，拟合只读取带测量误差的代理量。')
    b.math('min Σ ρₕ(‖Lᵢ [uᵢ − bᵢ − 平均投影ᵢ]‖) + 相机、时钟及反弹先验代价')
    b.p('LᵀL 是像素协方差的逆。联合未知量包括首触时刻、二维位置、两侧三维速度、非参考机时差和每台相机的 10 个标定扰动。固定 A 机时钟，以免所有时间一起漂移。')
    b.links([2,4])

    b.page('G0–G3、G5　 /　 准入','先检验数值精度，再比较方法')
    b.lead(f'在与估计模型相符的理想夹具上完成 {num(g["numerical_reads"])} 次结果检查，最大平面误差为 {g["max_mm"]:.3g} mm。切换到训练后的可靠性映射并加入有限曝光，最大值为 {f(m.max_mm.max(),5)} mm。')
    b.tab(['门禁','检查项目','记录'],[
        ['G0','坐标、尺度、时钟与观测合同','通过'],
        ['G1','随机相位、2 / 3 / 4 机位、时钟平移','通过'],
        ['G2','动力学收敛、触地事件、印记极值','通过'],
        ['G3',f'{g["derivative_blocks"]} 组导数 × 4 步长、{g["linear_solves"]} 次线性求解对照','通过'],
        ['G5','观测字段白名单、隐藏标签置换、会话隔离','通过']])
    b.h('保留原始基线的失败记录')
    b.p(f'按帧号三角化再作直线插值的 B1 raw 通过了精确对齐的线性夹具。在弯曲或未对齐的物理轨迹上有 {g["diagnostic_raw_fails"]} 组未过线。按预先登记的修正路线加入观测时刻对齐和加速度补偿，得到 B1-C。原版只作诊断，后续表中仍列出它的实际误差。')
    b.h('冻结前只看拟合与开发会话')
    b.p('每个种子用 4,000 球学习像素偏差与条件方差，另用 1,000 球选择参数。B3 与联合模型按同一规则搜索 18 组设置，均选 Huber 阈值 4、最多 8 次迭代、重投影均方根上限 16 px、主元比上限 10⁹。')
    b.p(f'开发阶段批量吞吐折合 P95 为 {f(1000*cfg["budget"]["dev_p95_seconds_per_ball"],3)} ms/球。主面板每种子 {num(cfg["budget"]["core"])} 球，次要面板每种子 {num(cfg["budget"]["factor"])} 球。没有依据测试结果调整参数或追加主样本。')
    b.box('以会话为簇，在三个种子内独立重抽 5,000 次。同一球的不同方法、视角和条件同时入样。误判率单组区间用 Wilson 方法，配对差用分层自助法。除主终点以外的比较用于定位问题。')
    b.note('证据文件见 admission/gate.json、development/postmapping.csv 与 protocols/frozen_thresholds.yaml。')

    b.page('P2-C　 /　 对照组','让各方法使用相同的观测')
    b.lead('模拟 120 fps、1920 × 1080 的相机。每台最多给出 25 帧，覆盖约 200 ms。入射速度为 15 至 30 m/s，入射俯角为 10° 至 25°。')
    b.p('双目间距 12 m，公开帧相位独立。热身前非参考机残余时差在正负四分之一帧内均匀采样。用 24 个额外信号估计均值，均值误差标准差 0.5 ms，帧抖动标准差 0.05 ms。曝光 0.125 至 0.5 ms，随机漏检率 5%。')
    b.tab(['方法','平面均值','中位数','RMSE','P95','最大值','法向均值','时间均值'],
      [[NAMES[z.method],*[f(z[k]) for k in ['xy_mean','xy_median','xy_rmse','xy_p95','xy_max','normal_mean']],f(z.time_mean,3)] for _,z in core.iterrows()],
      'First contact errors in mm and absolute time error in ms.',['Method','Mean','Median','RMSE','P95','Max','Normal','Time'],7,True)
    b.note('位置单位 mm，时间单位 ms。法向列取首触球心 x 方向绝对误差。各方法使用同一候选窗，误差统计限于有效输出。')
    b.h('主比较为什么用 B3 + dt')
    b.p('B2 分别拟合反弹前后，B2 + dt 允许调整时钟。B3 参照 Xiao 等人的异步因子图，用飞行状态、速度、有效自旋、反弹和相机因素建模。确定性的状态转移用动力学消元，采用整窗批量求解，未复刻原系统的检测器与增量求解器。')
    b.p('B3 raw 直接用原始时间。B3 fixed 读取热身信号后固定时间。B3 + dt 和 Ours 共用热身数据、整帧候选搜索和连续时间微调。前者用瞬时、等权观测，后者在触地状态上显式连接两段飞行并考虑曝光与观测可靠性。')
    b.links([0])

    b.page('P2-C　 /　 近线判罚','最难判的是离线不到 5 毫米的球')
    b.fig('02_calls','按真实印记边缘到线的绝对距离分组。横向错位仅为显示区间。最后一组上界由生成范围决定。')
    z=d[(d.condition==main)&(d.method=='Ours')&(d.decoder=='common')&~d.bin.isin(['tangent','all'])]
    b.tab(['距离（mm）','有效','内判外','外判内','准确率','误判率','95% 区间'],
          [[r1.bin.replace('inf)','150]'),num(r1.valid),int(r1.in_out),int(r1.out_in),pct(r1.accuracy),pct(r1.wrong_rate),
             '['+pct(r1.wrong_lo)+', '+pct(r1.wrong_hi)+']'] for _,r1 in z.iterrows()],
          'Joint solver, fixed contact decoder. Intervals are Wilson 95 percent.',['Range (mm)','Valid','In-out','Out-in','Correct','Wrong','Interval'],0,True)
    z0=z.iloc[0]
    b.p(f'联合模型的 {int(c.wrong)} 次误判中，{int(z0.wrong)} 次发生在第一组。更远的分组里即使没有观察到错误，真实误判概率仍可能大于零。各组样本量由仿真抽样指定，不能用总误判率推算一场比赛会错判几个球。')
    b.box('这里要求每个有效球必须给出界内或界外。下一阶段将把难以确定的球交给人工复核，单独报告复核比例以及剩余自动判罚中的错误。')

    b.page('P2-C　 /　 输出定义','球印解码和观测时间怎样影响结果？')
    b.p('主判罚只使用各方法的首触位置与入射速度，共用冻结的反弹参数。辅助判罚改用各自估出的出射速度。表中给出印记绝对误差 P95 以及二者配对差的区间，单位为 mm。')
    b.tab(['方法','公共解码','各自出射','变化的 95% 区间','公共误判','出射误判'],
          [[NAMES[q.method],f(q.edge_p95,3),f(q.native_p95,3),ci2(q,'native_minus_common_p95',4),int(q.edge_wrong),int(q.native_wrong)]
             for _,q in v[v.condition==main].iterrows()],
          'Shared incoming and method-specific outgoing decoding. Errors in mm, wrong calls in counts.',
          ['Method','Common','Own','Change CI','Wrong 1','Wrong 2'],7,True)
    b.note('变化按各自出射减去公共解码计算。此处反弹和形变的真值均按标称参数生成，两种解码在真实材料上的差距仍需实拍测量。')
    b.h('只用过去帧，或给出真实曝光时间')
    sel=ordered(our,['C_window_warm','C_window_exact','C_past_warm','C_past_exact'],'condition')
    b.tab(['Ours 条件','有效球','平面均值（mm）','边缘 P95（mm）','时间均值（ms）'],
          [[name,num(q.valid),f(q.xy_mean),ci(q,'edge_p95'),f(q.time_mean,3)]
           for name,(_,q) in zip(['整窗 · 热身','整窗 · 真时间','仅过去 · 热身','仅过去 · 真时间'],sel.iterrows())],em=0,tight=True)
    b.p('仅过去组在初始化之前按公开帧时间截断，最后可用时刻为候选中心前 30 ms，只估入射段。给出真实曝光时刻的组用于解释时钟误差。在当前设置下，丢掉反弹后的观测比保留热身测时误差影响更大。')

    b.page('P2-V、F3　 /　 机位与同步','增加视角能否补偿机位过近？')
    b.fig('03_geometry','左图改变前两台相机的间距，再加入固定的第三、第四机位。右图改变热身之后的固定时差，比较是否允许继续校时。竖线为 95% 区间。')
    z=our[our.group=='V']
    b.tab(['间距（m）','平均夹角','双目失败','双目 P95','三目 P95','四目 P95'],[
      [v0[4:],f(z0.iloc[0].angle_avg),str(int(z0.iloc[0].invalid))+'/'+str(int(z0.iloc[0].n)),*[f(y1.edge_p95) for _,y1 in z0.iterrows()]]
      for v0,z0 in z.groupby('series',sort=False)],'Geometry of cameras A and B and edge P95 (mm) by view count.',
      ['Base (m)','Angle (deg)','2-view fails','Two','Three','Four'],tight=True)
    b.p('首对夹角为真值位置处两条视线的平均夹角，单位为度。窄间距时有些球无法解算，表内 P95 只计成功输出。增加机位同时改变了几何构型和观测数量，两种作用没有分离。')
    o1=pick(our,condition='F3_residual_1')
    o2=pick(s,condition='F3_residual_1',method='NoClock')
    o3=pick(our,condition='F3_jump_1')
    b.box(f'固定晚一帧时，允许校时把 P95 从 {f(o2.edge_p95)} 降至 {f(o1.edge_p95)} mm。若时间戳在窗中心突然跳变一帧，同一求解器的 P95 达 {f(o3.edge_p95)} mm。单一时差参数无法同时校正跳变两侧。')
    b.note('每格 1,536 个会话。正偏移指真实曝光中点晚于校正后的时间标签。120 fps 下 1 帧约为 8.33 ms。')

    b.page('P2-A　 /　 2³ 析因','把三项改动逐一拆开')
    b.fig('06_ablation','左侧分段独立，右侧连接同一次触地。每组依次切换时差微调和各向异性权重。两图纵轴范围不同，点和竖线表示 P95 及 95% 区间。')
    z=s[s.group=='A']
    b.tab(['组合','共同设置以外的开关','时间均值（ms）','边缘 P95（mm）','误判率'],
          [[q.method[1:],txt,f(q.time_mean,3),ci(q,'edge_p95'),pct(q.wrong_rate)]
           for txt,(_,q) in zip(['全部关','方向','时钟','时钟、方向','触地','触地、方向','触地、时钟','全部开'],z.iterrows())],tight=True,em=7)
    b.p('组合按联合触地、时钟微调、方向加权排序。每项主效应取其余开关四种设置下的开减关平均值。所有组合共用 1,536 个会话。')
    b.box('印记 P95 主效应（mm）　'+'　'.join(n+' '+ci(q,'edge_p95') for n,(_,q) in zip(['联合触地','时钟','方向'],a.head(3).iterrows()))+'。方向加权的区间跨过零。')

    b.page('P2-B　 /　 模型细节','阻力、反弹和曝光各起了多大作用？')
    b.p('从完整方法出发，一次改一项。正的 P95 差表示改动后误差增加。这里的反弹项是速度软约束，去掉它仍保留触地连续性。用真特征的行只作诊断。')
    qrows=[]
    for _,zz in p[p.group=='B'].iterrows():
        yy=pick(s,group='B',method=zz.treatment)
        qrows.append([zz.treatment,f(yy.edge_p95,3),ci(zz,'edge_p95_diff',3),f(yy.time_mean,3),pct(yy.wrong_rate)])
    b.tab(['变体','边缘 P95','相对完整方法之差（mm）','时间（ms）','误判率'],qrows,
          'One change relative to the joint solver. Edge P95 in mm, time MAE in ms.',
          ['Change','P95','Delta and 95 percent CI','Time','Wrong'],[0,5],True)
    b.p('NoDrag 去掉空气阻力，NoBounce 去掉反弹先验，NoExposure 用曝光中点，NoBias 关闭偏差修正，NoRobust 使用平方损失，NoPose 固定标定值。最后三项依次取消特征权重、使用理想特征、关闭整帧候选搜索。')
    b.h('三项开关是否相互依赖')
    b.tab(['交互项','边缘 P95 差中差及区间（mm）'],
       [[txt,ci(q,'edge_p95')] for txt,(_,q) in zip(['触地 × 时钟','触地 × 方向','时钟 × 方向','触地 × 时钟 × 方向'],a.iloc[3:].iterrows())],tight=True)
    b.note('主分布曝光短，不主动注入系统检测偏置和粗大离群点。在这样的条件下，一些改动的影响很小。运动模糊造成的定位噪声与跨曝光积分效应另在 F4 分开扫描。')

    b.page('P2-O　 /　 遮挡与误检','触地时哪几帧最需要保住？')
    b.fig('04_occlusion','遮挡按时间在首触两侧对称移除观测。离群试验另加每坐标标准差 9 px 的噪声。竖线为 95% 区间。')
    cases=[('O_gap1_0','Ours','默认'),('O_gap1_64','Ours','B 机缺 64 ms'),('O_both_64','Ours','双机缺 64 ms'),('O_miss_0.5','Ours','随机漏检 50%'),
           ('O_outlier_0.05','Ours','离群 5% · Huber'),('O_outlier_0.05','NoRobust','离群 5% · 平方')]
    rows=[]
    for cell,k,name in cases:
        y=pick(s,condition=cell,method=k)
        rows.append([name,num(y.valid),int(y.invalid),ci(y,'edge_p95'),f(y.time_mean,3),pct(y.wrong_rate)])
    b.tab(['联合模型条件','有效','失败','边缘 P95（mm）','时间（ms）','误判率'],rows,em=[2,4],tight=True)
    b.p('缺失时间相同，两台相机同时看不见球带来的损失更大。离群点达到 5% 时，鲁棒核能明显压低尾部误差。随机漏检组存在求解失败，比较各自有效集时，应同时看失败数。')
    b.note('分母为每格 1,536 个会话。各方法独立有效、共同有效和成对有效的统计分别在 summary、common_valid 和 paired 中。失败原因见 failures。')

    b.page('F1–F7　 /　 控制变量','把误差来源换算成毫米')
    b.fig('05_budget','每项均减去本扫描的参考水平，按共同有效会话计算 P95 差与 95% 区间。不同干预的大小并不等价，不能直接相加。')
    zz=p[(p.contrast=='levels')&(p.treatment=='Ours')]
    ids=['F1_rotation_0.1','F1_center_10','F2_line_5','F3_residual_1','F4_joint_2','F5_bias_0.25','F6_cd_0.6','F7_contact_center_6']
    labels=['姿态标准差 0 → 0.1°','机心标准差 0 → 10 mm','底线位置 0 → +5 mm','残余时差 0 → +1 帧','曝光 0 → 2 ms','沿拖影偏置 0 → 0.25 倍长度','阻力系数 0.507 → 0.60','接触时长 4 → 6 ms']
    rows=[]
    for name,id0 in zip(labels,ids):
        y=pick(zz,condition=id0)
        rows.append([name,num(y.both_valid),f(y.edge_ref_p95),f(y.edge_treat_p95),ci(y,'edge_p95_diff')])
    b.tab(['干预','配对数','原 P95','新 P95','变化（mm）'],rows,tight=True,em=[0,7])
    b.p('同一组标准随机量只改变一个因素。接触时长这行固定首触球心，允许球印改变。另有保持真实边缘距离不变的试验。F4 分别保留积分偏移、定位噪声或二者共同作用。')
    b.note('标定变化同时施加到每个相机，位姿各分量独立。线位置、畸变、漂移、风、自旋、恢复系数、摩擦、形变、滑移以及全部正负扫描见附表 all_conditions。')

    b.page('范围检查　 /　 可辨识性','有些候选窗会给出错误的确定答案')
    b.lead('模型假定候选窗内有一个主要触地事件。为了看清这个前提的影响，另生成无触地、跨机错配和两次触地三组异常样本。')
    cases=x[x.method=='Ours']
    b.tab(['异常类型','总数','输出结果','拒绝','输出比例'],
       [[lab,int(y.n),int(y.accepted),int(y.rejected),pct(y.accept_rate)] for lab,(_,y) in
          zip(['从空中飞过','相机间目标错配','两个触地事件'],cases.iterrows())],em=2)
    b.p('两次触地时，求解器通常仍给出一个结果。高输出率在这里说明歧义没有被拒绝。接入比赛视频前，应在轨迹关联阶段检查不同机位是否跟着同一颗球，并拆开可能包含多次触地的候选窗。')
    b.h('误差源会相互作用')
    z=i[(i.method=='Ours')&i.effect.str.contains('*',regex=False)]
    b.tab(['两因素变化','共同有效','P95 差中差及区间（mm）'],
        [[txt,num(y.common),ci(y,'edge_p95')] for txt,(_,y) in zip(
            ['残差 0 → 1 帧 × 间距 12 → 1 m','曝光 0.125 → 2 ms × 球速 15 → 30 m/s',
             'B 机缺口 0 → 32 ms × 双目 → 四目','阻力 0.507 → 0.6 × 俯角 10° → 25°'],z.iterrows())],tight=True)
    b.p('差中差指一种因素改变后，另一种因素的影响变化了多少。每组起始 1,536 球，只比较四种设置下均有结果的球。首组丢失较多，不能从负的交互项推断窄机位更好。')
    obs=parse(home/'observability/summary.json')
    b.box(f'在 {obs["rank_sessions"]} 个开发会话中，固定标定时的 10 个运动和时钟自由度全部满秩。放开所有标定参数后，观测矩阵秩的中位数为 {int(obs["rank_with_pose"])}/30。单球不足以重新标定整套相机，必须保留外部标定和时钟先验。')

    b.page('运行记录　 /　 复核','算法用时与可复查材料')
    latency=read(home,'latency')
    b.p('用独立进程记录首次调用，再在单线程下逐球计时。预处理、初始化和优化计入总耗时。下表首列时间为秒，其余为毫秒。各分项取各自的分位数，不能直接相加。')
    b.tab(['方法','首次（s）','中位数','P95','初始化 P95','求解 P95','到上限'],
       [[NAMES[z.method],*[f(z[k],3) for k in ['first_call_s','p50_ms','p95_ms','p95_init_ms','p95_solve_ms']],pct(z.cap_fraction)] for _,z in latency.iterrows()],
       'Single-thread latency. First call in seconds, warm times in ms.',['Method','Cold','Median','P95','Init','Solve','Cap'],7,True)
    b.p(f'每种方法调用 {num(latency.iloc[0].n_calls)} 次，共用 {num(latency.iloc[0].unique_sessions)} 个开发会话。整窗判罚要等候选中心后约 100 ms 才能收齐数据。表中未计相机读出、检测器、传输和界面耗时，不能直接当作比赛系统的端到端延迟。')
    b.h('复核入口')
    b.p(f'独立核验读取 {num(audit["files"])} 个文件，核对 {num(audit["checked_predictions"])} 份封存预测和 {num(audit["checked_rows"])} 行评分。随机抽查 {audit["contacts"]} 条印记，独立极值计算与原值的最大差为 {audit["max_contact_difference_mm"]:.2g} mm。')
    b.p('phase2/records 保存公开观测、私有标签、各方法预测及摘要。phase2/tables 的 per_seed 给出每个种子的结果，decisions 保留各桶两类误判和有效分母，paired 给出差值区间。audit/verification.json 另用直接抽样复算主区间。')
    b.box('下一步优先检查模型给出的误差范围是否覆盖真实落点。重点复查时钟跳变、过窄机位和接触时长失配，评估这些条件下人工复核还能拦住多少错判。')
    b.write()
    data=error_rows(s,['condition','method'])
    pairs=[[y.condition,y.treatment,y.reference if y.contrast=='methods' else 'level '+str(y.reference_level),
            int(y.both_valid),ci(y,'edge_p95_diff'),int(y.new_fail),int(y.rescued)] for _,y in p.iterrows()]
    flags=[[y.effect,ci(y,'edge_p95'),ci(y,'xy_p95'),ci(y,'time_mean',3)] for _,y in a.iterrows()]
    supplement(b,[('Condition and method. Edge mm, absolute normal mm and time ms',
                   ['Cell','Method','Valid','Mean','Median','RMSE','P95','Max','Norm','Time','Wrong'],data),
                  ('Paired changes, edge P95 in mm and new failures or recoveries',
                  ['Cell','Method','Against','Pairs','Delta and CI','Lost','Back'],pairs),
                  ('Factorial contrasts in mm and ms',['Contrast','Edge P95','XY P95','Time MAE'],flags)])


if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
