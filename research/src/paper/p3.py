"""Report rendered entirely from locked primary and tagged supplemental records."""
from .book import *
from .fig3 import graphics,PN,PL,EL,MC,ENG
from .cases import DOMAIN
from .appendix import supplement
from src.inference.conformal import POSITION,DISTANCE

def cpct(y,k='coverage',d=2):
    return '['+pct(y[k+'_lo'],d)+', '+pct(y[k+'_hi'],d)+']'


def make(run,out):
    h=run/'phase3';t=h/'tables'
    audit=parse(h/'audit/verification.json')
    assert audit['verified']
    summary=read(t,'summary')
    mc=read(h/'mc','summary')
    rep=read(h/'rank_check','repetitions');rr=read(h/'rank_check','results')
    rank=read(h/'audit','rank_reference')
    b=Book(run,out,'Phase3','落点不确定性、共形校准与人工复核','PHASE 3')
    c,w,r,area,co,z=[read(t,n) for n in ['coverage','policy','matched','area','quantiles','sources']]
    graphics(b.figure_dir,h,t,c,mc,w,rep)
    main=c[c.domain=='ID']
    ct=main[main.nominal==95]
    cx=pick(ct,method='MahalanobisCP')
    cd=pick(ct,method='EdgeCP')
    binary=pick(w,domain='ID',policy='binary')
    cp=pick(w,domain='ID',policy='cp')
    bad=pick(c,method='EdgeCP',domain='S2_jump',nominal=95)
    b.page('P3-C、R　 /　 核心结果','哪些近线球应该交给人工复核？')
    b.lead(f'在 {num(cp.n)} 个新的模拟会话中，给每个球强制判罚会错 {int(binary.wrong)} 次。使用 95% 共形边缘区间后，系统自动判了 {num(cp.auto)} 个，判错 {int(cp.wrong)} 个，其余 {num(cp.manual)} 个留给人工。')
    b.fig('06_regions','每个设置按编号取首个有效球，坐标以估计的首触球心投影为原点。两图各自等比例，坐标量程不同。椭圆表示位置不确定性。')
    b.h('平面位置和球印边缘分别检验')
    b.p(f'目标 95% 时，真实球心投影落在预测椭圆内的比例为 {pct(cx.coverage)}，真实球印边缘落在预测区间内的比例为 {pct(cd.coverage)}。本次主测试两项都低于目标。用另外 36 对独立样本检查波动，结果单列在第 7 页。')
    b.box(f'一帧时钟跳变让边缘覆盖率降到 {pct(bad.coverage)}。这时系统仍经常给出很窄的区间。采集端必须先识别掉帧和时钟异常，仅靠复核策略拦不住这类错判。')
    b.note('本阶段只评估已给定候选窗的单次触地。模拟的人工复核只有工作量记录，没有假定人工一定能判对。')

    b.page('P3-M　 /　 一阶传播','四类误差怎样传到同一个落点')
    b.p('在联合优化收敛位置，保持当前鲁棒权重和可见帧不变。令 H 表示含先验的高斯牛顿矩阵，q 为标准化平面位置，其余未知量记作 ν。下式把速度、时差和相机参数的不确定性保留在平面位置中。')
    b.math('Σᴸ = D [ Hqq − Hqν (Hνν)⁻¹ Hνq ]⁻¹ Dᵀ　　D = 20 mm × I₂')
    b.p('另一路计算每个扰动对输出的影响。J 是投影对待估状态的导数，W 是加上鲁棒权重的像素精度矩阵，B 将状态增量转为位置、印记边缘和触地时间。')
    b.math('K = B H⁻¹ JᵀW　　 Σ = Σⱼ (K Aⱼ − Eⱼ) (K Aⱼ − Eⱼ)ᵀ')
    b.p('Aⱼ 把一单位标准扰动转到每帧像素。Eⱼ 是同一扰动直接造成的真值移动。例如接触时间改变时，出射轨迹和真实球印会一起变。先作差再计算协方差，才能保留两者的相关性。')
    b.h('源域测试集的平均方差预算')
    y=ordered(z[z.domain=='ID'],MC+['laplace'],'source')
    b.tab(['来源','法向方差','沿线方差','边缘方差','边缘尺度（mm）'],
          [[lab,f(a.x_var),f(a.y_var),f(a.edge_var),f(a.edge_rms_sd)] for lab,(_,a) in
           zip(['检测','相机标定','时钟与帧抖动','接触参数','传播总和','Hessian 近似'],y.iterrows())],
          'Mean marginal variance in square mm, root mean variance in mm.',
          ['Source','Normal','Along','Edge','RMS SD'],4,True,
          [[a.source,f(a.x_var),f(a.y_var),f(a.edge_var),f(a.edge_rms_sd)] for _,a in y.iterrows()])
    b.note('同台相机整段共用标定扰动和残余时差，帧抖动独立。接触先验标准差依次为 0.2 ms、0.02、0.02、0.04 和 0.5 mm，对应时长、恢复系数、摩擦、法向尺度和附加滑移。源域真值接触参数固定，预测保留这部分不确定性。线位置按已知处理。')

    b.page('P3-M　 /　 完整重估','用 18 万次重优化核对传播近似')
    b.p('三个种子各抽 24 个独立开发会话，固定球、相机、采样相位、曝光和初始漏检。逐源及共同重新抽取扰动，每个组合重做 500 次成像、初始化和优化。做误差统计时只把 72 个父球作为独立单位。')
    b.fig('01_mc','经验方差和预测方差分别在父球间汇总后相除。左为二维方差之和，右为印记法向边缘。虚线为完全一致。按根种子内父球重抽 5,000 次给出 95% 区间。')
    m=ordered(mc[mc.scope=='pooled'],MC,'source')
    b.tab(['来源','一阶 SD','经验 SD','边缘方差比及区间','偏差','换段比例'],
          [[a.source,f(a.d_pred_sd,3),f(a.d_sd,3),ci(a,'d_ratio',3),f(a.d_bias,3),pct(a.branch_rate)] for _,a in m.iterrows()],
          'Parent means of edge SD and signed bias (mm), variance ratios and segment changes.',
          ['Source','Pred. SD','MC SD','Var. ratio and CI','Bias','Switch'],4,True)
    a=m.iloc[-1]
    b.p(f'共同扰动的 {num(a.n)} 次求解中，{int(a.failed)} 次未给出结果。有 {pct(a.branch_rate)} 的成功求解至少一帧跨过接触段分界。在主轴明显分开的 {int(a.orientable)} 个父球上，主轴方向差中位数为 {f(a.axis_med)}°。')
    b.note('表中 SD 先按父球计算再平均。方差比只评价离散程度，单次系统偏差和较大的域变化须另查。每案特征值、方向、帧掩码变化、分位误差和标准化偏差见 mc/cases.csv。')

    b.page('G4、G5　 /　 校准合同','校准样本只承担一项工作')
    b.lead('先锁定求解器和有效性规则，在完全独立的会话上给区间定大小。最后才打开同分布测试和偏移测试。所有测试域共用源域的分位数。')
    b.h('同一批独立校准会话，两套分数分开排序')
    b.math('sₚ = √[(q̂ − q)ᵀ Σq⁻¹ (q̂ − q)]　　　 sᵈ = |d̂ − d| / σd')
    b.p('位置用马氏距离，边缘用标准化距离误差。对每个种子、目标和覆盖水平分别取第 k 小值，k = ceil[(m + 1)(1 − α)]。当 k 大于有效校准数 m 时给出全空间。位置和边缘分别具有边际目标，二者同时覆盖的概率没有单独保证。')
    qrows=[]
    for seed,g in co.groupby('seed'):
        for t in (90,95):
            qq=pick(g,method='MahalanobisCP',nominal=t)
            qrows.append([str(seed),str(t)+'%',int(qq['count']),int(qq['index']),f(qq.q,4),f(pick(g,method='EdgeCP',nominal=t).q,4),
                          f(pick(g,method='EuclideanCP',nominal=t).q,3)])
    b.tab(['种子','目标','有效 m','第 k 项','位置倍数','边缘倍数','圆半径（mm）'],qrows,
          'Per-model marginal calibration quantiles. Euclidean radius in mm.',
          ['Seed','Target','m','k','MD','Edge','Radius'],tight=True)
    b.p('预测椭圆半轴为位置倍数乘以平面协方差特征值的平方根，面积为 π 乘两个半轴。距离区间的半宽为边缘倍数乘以 σd。求解无效或方差不合格时，记录为全空间并转复核，不用零宽区间代替。')
    b.box(f'独立复核从封存的长短轴、旋转角和区间端点重新判定 {num(audit["sets"])} 个测试会话的覆盖状态。按序重取校准阈值的最大数值差为 {audit["max_order_error"]:.2g}。')
    b.links([1])

    b.page('P3-C　 /　 同分布测试','面积缩小了，覆盖率也有变化')
    b.fig('02_id','目标为 95%。前三种方法显示固定规则下的会话自助区间。两种共形方法同时重抽校准与测试会话，重算阈值。左右图均为 95% 统计区间。')
    names={'Gaussian':'传播高斯','Laplace':'Hessian 高斯','DevFixed':'开发固定尺度','EuclideanCP':'欧氏半径共形','MahalanobisCP':'马氏位置共形',
           'RawEdge':'传播高斯','LaplaceEdge':'Hessian 高斯','DevEdge':'开发固定尺度','AbsoluteCP':'绝对距离共形','EdgeCP':'标准化边缘共形'}
    b.tab(['位置方法','覆盖数','实测覆盖','95% 统计区间','平均面积（mm²）'],
       [[names[y.method],num(y.hit),pct(y.coverage),cpct(y,'pipeline_coverage' if y.method.endswith('CP') else 'conditional'),f(y.size_mean)]
           for _,y in ordered(ct,POSITION).iterrows()],tight=True,em=4)
    b.p('传播高斯直接用二维卡方半径。Hessian 高斯使用消元后的局部协方差。固定尺度来自开发集平面均方误差的一半再开方。欧氏共形为同一模型的每个有效球给相同半径，马氏共形保留逐球尺度和方向。')
    eu=pick(ct,method='EuclideanCP')
    b.box(f'马氏椭圆平均面积比欧氏圆小 {pct(1.-cx.size_mean/eu.size_mean)}，实测覆盖也低 {f((eu.coverage-cx.coverage)*100)} 个百分点。两者工作点不同，不能仅按面积判定孰优。')

    b.page('P3-C　 /　 两种目标','边缘区间有多宽？')
    b.lead('印记边缘除了受首触位置影响，还随速度、压缩和滑移而变。直接标定边缘距离，可分别检查它的宽度和覆盖率。')
    rows=[]
    for name in DISTANCE:
        for t1 in (90,95):
            q=pick(main,method=name,nominal=t1)
            rows.append([names[name],str(t1)+'%',num(q.hit),pct(q.coverage),
                         cpct(q,'pipeline_coverage' if name.endswith('CP') else 'conditional'),f(q.size_mean),f(q.size_p95)])
    b.tab(['边缘方法','目标','覆盖数','覆盖率','95% 区间','平均宽','P95 宽'],rows,tight=True,em=[8,9])
    b.note('宽度为上下界之差，单位 mm。高斯区间使用双侧标准正态分位数。绝对距离共形只排序边缘绝对误差，标准化版本另除以每个球的预测尺度。')
    b.h('两个目标的同分布结果')
    core=main[main.method.isin(['MahalanobisCP','EdgeCP'])]
    b.tab(['方法','目标','有效分母','覆盖率','固定校准集','重新抽校准集'],
        [[y.method,str(int(y.nominal))+'%',num(y.eligible),pct(y.coverage),cpct(y,'conditional'),cpct(y,'pipeline_coverage')]
         for _,y in core.iterrows()],
         'Marginal coverage and two types of 95 percent cluster intervals.',['Score','Target','Valid','Hit','Fixed cal','Refit cal'],tight=True)
    b.p('固定校准集的区间只反映测试样本波动。重新抽校准集的区间还包括阈值变化。两者都固定已训练好的模型。交换性下的边际覆盖结论并不保证在这一次测试中恰好达标。')

    b.page('补充检查　 /　 事后诊断','换一批校准球，结果还会偏低吗？')
    b.p('原主测试的马氏椭圆覆盖低于目标。保留原结果之后，记录追加诊断方案。对三个已冻结模型各取 12 对新的校准和测试会话，每对分别为 2,000 球与 4,000 球。所有模型、分数和阈值规则不动。')
    b.fig('03_pairs','每列为一批独立重复，颜色与点形区分种子。点为测试覆盖率，误差棒是该次已定阈值下的 Wilson 95% 区间。虚线为 95% 目标。')
    b.tab(['方法','目标','对数','平均覆盖','95% 区间','最小','最大'],
      [[y.method,str(int(y.nominal))+'%',int(y.units),pct(y.coverage),cpct(y),pct(y.min_pair),pct(y.max_pair)] for _,y in rr.iterrows()],
       'Additional calibration-test pairs only. Stratified by the fixed model.',['Method','Target','Pairs','Mean','CI','Min','Max'],tight=True)
    base=pick(rank,method='MahalanobisCP',t=95)
    b.p(f'若分数连续可交换，校准第 k 个顺序统计量对应的概率服从 Beta(k, m + 1 − k)。三根种子独立时，原规模下 95% 目标的覆盖率参考范围为 {pct(base.lower)} 至 {pct(base.upper)}。原位置结果低于此范围。')
    b.box('额外重复没有持续出现同样幅度的偏低。表中以校准和测试对为单位重抽，不把追加数据并入主表。无法据此保证每次部署都能达到名义覆盖。')

    b.page('P3-S1–S4　 /　 域偏移','时钟跳变和接触失配最危险')
    b.fig('04_shift','保持源域分位数，每种偏移另用 3,000 个会话。图中只统计有效输出，竖线同时计入校准和测试的抽样波动。')
    b.h('四组变化怎样设置')
    b.p('机位组将第二台相机移到距首机 1 m 的位置，或分别加入第三和第四台相机。新相机保留常规标定，使用源域给出的区域倍率。')
    b.p('曝光和时钟组分别设置 1 至 2 ms 曝光、热身后正负 0.5 至 1 帧残差、0.5 ms 抖动、窗口中心正负一帧的时间戳跳变，并做四项同时出现的对照。')
    b.p('运动组将球速提高至 30 至 40 m/s，或把入射角降到 5° 至 10°，另测二者同时发生。接触组改为 6 ms 接触并增加 3 mm 滑移。多重组同时使用 1 m 间距、2 ms 曝光、一帧残差和 35 m/s 球速。')
    b.box('若时标在窗内突然改变，拟合只能找一个折中的固定时差。局部模型仍可能给出很小的方差。接触过程失配会改变形状和运动规律，源域分位数同样无法自动补救。')

    b.page('跨域明细　 /　 95% 目标','覆盖率、面积与无解要放在一起看')
    rows=[]
    for name in DOMAIN:
        q=pick(c,method='MahalanobisCP',domain=name,nominal=95)
        e=pick(c,method='EdgeCP',domain=name,nominal=95)
        u=pick(w,domain=name,policy='cp')
        rows.append([DOMAIN[name],num(q.eligible),int(q.fallback),pct(q.coverage),f(q.size_mean,1),pct(e.coverage),f(e.size_mean),pct(u.review),pct(u.risk)])
    b.tab(['设置','有效','回退','位置','面积','边缘','全宽','复核率','风险'],rows,em=[0,7,12],tight=True)
    b.note('位置与边缘两列为有效集覆盖率。面积为平均椭圆面积（mm²），全宽为平均边缘区间宽度（mm）。风险只统计自动判罚的球。回退样本用全空间表示并转复核。')
    d=pick(c,method='EdgeCP',domain='S4_multiple',nominal=95)
    b.h('为什么有的极端组合看起来还不错')
    b.p(f'多重偏移时，有 {int(d.fallback)} 个球不能得到有界区间。留下的 {num(d.eligible)} 个球边缘覆盖率为 {pct(d.coverage)}。把回退记为全空间，所有球的保守覆盖率为 {pct(d.all_hit_rate)}。这个数字没有反映无法给出有限范围的代价。')
    b.p('每个条件还按距离、球速、机位夹角和可见比例分组。样本不足的组不作可靠性承诺，空分母保留为 NA。跨域差相对于独立同分布测试计算，阈值保持冻结。')
    b.note('数值表见 phase3/tables/coverage.csv、subgroups.csv 和 versus_id.csv。分桶结果是条件描述，不能套用整体的边际保证。')

    b.page('P3-R　 /　 部署点','多复核多少球，可以少判错多少次？')
    b.lead('区间上界不大于零时判界内，下界严格大于零时判界外，其余交给人工。区间跨线时，系统保留本次观测和重投影残差，供回放核对。')
    ws=ordered(w[w.domain=='ID'],PN,'policy')
    b.tab(['规则','自动','复核','自动率','错判','内判外','外判内','自动风险'],
      [[lab,num(a.auto),num(a.manual),pct(a.coverage),int(a.wrong),int(a.in_out),int(a.out_in),pct(a.risk,3)] for lab,(_,a) in zip(PL,ws.iterrows())],
      'Deployment in ID. Errors conditional on automation.',['Policy','Auto','Review','Share','Wrong','In-out','Out-in','Risk'],3,True,
      [[lab,num(a.auto),num(a.manual),pct(a.coverage),int(a.wrong),int(a.in_out),int(a.out_in),pct(a.risk,3)] for lab,(_,a) in zip(EL,ws.iterrows())])
    b.p('固定距离带取开发会话中预测距离绝对值的下四分位数，目标约 75% 自动率。原始标准差带取 1.96σ。共形带取独立校准集的 95% 边缘倍率。规则在读取测试真值前已确定。')
    b.h('自动判错集中在哪些球')
    q=read(h/'tables','policy_bins')
    q=q[(q.domain=='ID')&(q.policy=='cp')&~q.bin.isin(['tangent','all'])]
    b.tab(['真实距离（mm）','总数','自动','错判','自动率','风险','风险 95% 区间'],
        [[a.bin.replace('inf)','150]'),int(a.n),int(a.auto),int(a.wrong),pct(a.coverage),pct(a.risk),cpct(a,'wrong')] for _,a in q.iterrows()],
        'Edge CP at 95 percent. Error on the automatic subset, Wilson intervals.',
        ['Distance','All','Auto','Wrong','Share','Risk','CI'],0,True)
    e=q.iloc[0]
    b.box(f'不到 5 mm 的球有 {num(e.n)} 个，只有 {int(e.auto)} 个自动判，仍判错 {int(e.wrong)} 个。这组风险达到 {pct(e.risk)}。不能把整体自动风险 {pct(cp.risk)} 套到最靠近底线的球上。')
    b.note(f'复核人员是否判对尚未测量。零错判不等于零风险，20 至 50 mm 组零错判的单侧 95% 上界为 {pct(q.iloc[2].wrong_upper_one_sided_95_zero,3)}。')

    b.page('P3-R　 /　 同自动率比较','相同自动率下，三条曲线十分接近')
    b.fig('05_risk','二元判罚只有一个工作点。其他策略按置信度排序，保留并列整组，显示可达范围。误差棒是抽取工作点的 Wilson 区间，表中另列分层重抽结果。')
    vals=[]
    for target in [.50,.75,.9,.95]:
        pts=[pick(r,domain='ID',target=str(target),policy=k) for k in PN[1:]]
        vals.append([pct(target,0),*[pct(a.risk,3) for a in pts],cpct(pts[-1],'risk',3) if pts[-1].wrong else '≤ '+pct(pts[-1].wrong_upper_one_sided_95_zero,3)])
    b.tab(['自动率','固定距离','原始尺度','共形边缘','共形风险区间'],vals,
        'Risk at matched automation. Zero counts use a one-sided upper limit.', ['Auto','Fixed','Raw SD','CP','CP interval'],tight=True)
    ids=area[area.domain=='ID']
    b.p('在共同可达区间，阶梯曲线下面积为'+'、'.join(lab+' '+f(pick(ids,policy=k).common_area,5) for lab,k in zip(PL[1:],PN[1:]))+'。固定同一模型时，原始尺度和共形只差一个倍率，排序相同。多个模型合并后倍率不同，曲线略有差异。')
    b.p(f'在预设部署点，重新抽校准和测试会话后，共形自动率的 95% 区间为 {cpct(cd,"pipeline_auto")}，自动风险区间为 {cpct(cd,"pipeline_risk",3)}。测试曲线只用于比较，未据此改动部署点。')
    b.links([3])

    b.page('P3-K　 /　 失败复查','从高置信错判追到原始帧')
    b.p('对开发和封存样本分别建立三份名单。求解无效按编号排序，边缘误差按绝对值排序，自动误判按预测边缘绝对值与区间半宽的比值排序。每类最多列 15 个球，并对同分布样本单独重复。')
    y=read(h/'cases/sealed','top15')
    selected=y[(y.scope=='full')&(y.ranking=='confident_wrong')]
    row=selected.iloc[0]
    b.h('封存组置信度最高的误判')
    b.p(f'编号 {int(row.id)} 的真实边缘距离为 {f(row.reference)} mm，模型却给出 {f(row.estimate)} mm，区间半宽为 {f(row.half_width)} mm。按原规则判 {row.auto_call}。')
    b.tab(['对照','该球边缘绝对误差（mm）'],
          [[lab,f(row[k],3)] for lab,k in zip(['原始估计','改用真实曝光时间','改用真实相机','改用无噪质心','三项共同替换','给定真实入射状态'],
                                 ['edge','clock','camera','centroid','combined','incoming'])],em=1,tight=True)
    b.p(f'跨域榜中有 {int((selected.domain=="S2_jump").sum())} 个来自单独跳变，另 {int((selected.domain=="S2_joint").sum())} 个来自时钟与曝光共同变化。三项单独替换中，{int((selected.best_single=="clock").sum())} 个球在修正时间后误差最小。对照只帮助定位问题，不能解释为独立的因果贡献。')
    b.h('材料与接入建议')
    b.p('开发册与封存册分别保存在 cases/dev/report 和 cases/sealed/report。时间线记录逐帧可见性、拖影、时间残差、重投影残差和鲁棒权重。两册均不作为下一阶段困难样本的训练或挖掘来源。')
    b.box('实拍先记录帧计数器、曝光中点与公共闪光信号。检测到时钟断点时，先拆窗复查。另用近景参考相机测接触时长和球印，复核接触假设。这里尚未验证在线断点检测器或实拍覆盖率。')
    b.note(f'复核记录见 audit/verification.json。本次查验 {num(audit["disjoint_identifiers"])} 个编号，含 MC 重复标识。正式测试在冻结分位数后运行。附加校准重复独立保存在 rank_check。')
    b.write()
    supplement(b,[
        ('Coverage, eligible cases, fallbacks, mean area (mm2) or width (mm)',
        ['Domain','Method','Goal','Eligible','Fallback','Hit','Coverage','Mean size','All-space'],
        [[a.domain,a.method,int(a.nominal),int(a.eligible),int(a.fallback),int(a.hit),pct(a.coverage),f(a.size_mean),pct(a.all_hit_rate)] for _,a in c.iterrows()]),
        ('Deployment. Error among automatic calls and conditional 95 percent intervals',
         ['Domain','Policy','Auto','Review','Wrong','Rate','Risk','Wilson CI'],
        [[a.domain,a.policy,int(a.auto),int(a.manual),int(a.wrong),pct(a.coverage),pct(a.risk,3),cpct(a,'wrong',3)] for _,a in w.iterrows()]),
        ('Risk at matched reachable automation. Empty entries marked NA',
        ['Domain','Strategy','Goal','Actual','Risk','Wilson CI','Zero upper'],
        [[a.domain,a.policy,a.target,pct(a.coverage),pct(a.risk,3),cpct(a,'wrong',3),pct(a.wrong_upper_one_sided_95_zero,3)] for _,a in r.iterrows()]),
        ('Error by domain, edge and center mm, time MAE ms',
          ['Domain','Valid','Edge mean','Median','RMSE','P95','Max','XY P95','Normal','Time'],
          [[a.domain,int(a.valid),*[f(a[k],3) for k in ('edge_mean','edge_median','edge_rmse','edge_p95','edge_max','xy_p95','normal_mean','time_mean')]] for _,a in summary.iterrows()])])


if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
