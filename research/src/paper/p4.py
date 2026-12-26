"""Honest labelling and failure-driven simulation report."""
from .book import *
from .fig4 import ARMS,DOM4,LAB4,VS,COL,graphics
from .appendix import supplement
from .p3 import cpct
from studies.p4design import REF,HARD,BITS
LABEL=dict(zip(DOM4,LAB4))


def make(run,out):
    h=run/'phase4';t=h/'tables'
    audit=parse(h/'audit/verification.json')
    assert audit['verified']
    tags=parse(t/'statistics.json')['primary']
    keys=list(tags.values())
    read4=lambda name:read(t,name)
    core=lambda name:(lambda df:df[df.model.isin(keys)])(read4(name))
    bc,pair,matched,ps=[read4(n) for n in ('budget_curve','pairs','risk_pairs','pair_seed')]
    s,w,v,fail=[core(n) for n in ('summary','policy','coverage','failures')]
    cov=v[v.nominal==95]
    mine=read(h/'mining','cells')
    src=read(h/'mining','summary')
    post=read(h/'posthoc','groups')
    steps=read(h/'posthoc','summary')
    d=read(h/'direction','by_seed')
    b=Book(run,out,'Phase4','失败驱动的采样能提高落点精度吗？','PHASE 4')
    graphics(b,h,bc,pair,s,w,mine,post,d)
    pp=pair[pair.primary&(pair.treatment=='Targeted')]
    y=pp[pp.reference=='Random']
    b.page('P4-T　 /　 主比较','多生成难球，有没有带来精度收益？')
    b.lead('在 4,000 条基础轨迹上等量追加 2,000 条，定向组和随机组的印记边缘 P95 几乎相同。更换生成策略的差值区间均跨过零，本轮没有观察到稳定的尾部误差改善。')
    b.fig('01_deltas','每个点表示定向组减去横轴对照组的印记绝对误差 P95。负值有利于定向组。误差棒为按种子内独立会话重抽的 95% 区间。')
    rows=[]
    for domain in DOM4:
        q=pick(y,domain=domain)
        rows.append([LABEL[domain],num(q.n),num(q.both_valid),f(q.edge_treat_p95,3),f(q.edge_ref_p95,3),ci(q,'edge_p95_diff',3)])
    b.tab(['面板','总数','配对数','定向 P95','随机 P95','差及区间（mm）'],rows,
        'Targeted minus random, paired edge P95 in mm.',['Domain','Total','Valid pairs','Targeted','Random','Delta CI'],[0,1],True,
        [[tag]+row[1:] for tag,row in zip(DOM4,rows)])
    b.p('困难集扩大了近线、高速、长曝光、残余时差、遮挡和窄机位的出现概率。第三组另生成与前一阶段源域同分布的新轨迹，用来检查调整可靠性模型后的表现。没有重复使用已评分的球。')
    b.box('下一轮应优先检验图像检测器在高速拖影下是否真的产生方向性偏差，并在拍摄时记录时钟异常。当前定向样本可用来定位失败，尚无证据支持仅靠追加这些样本提高判罚准确率。')

    b.page('P4-M　 /　 采样依据','只用开发阶段的失败决定采样比例')
    b.p('用冻结的 B1-C、B2、B3 + dt 和联合模型解算同一批独立开发轨迹，每个种子 2,000 球。给定第 h 个组合，n 为球数，f 为联合方法无解或球印侧别判错的球数。主权重只看该方法。')
    rows=[]
    for method in ['B1','B2','B3matched','Ours']:
        z0=src[src.method==method]
        total=int(z0.n.sum());bad=int(z0.fail_or_wrong.sum())
        rows.append([NAMES[method],num(total),int(z0.invalid.sum()),int(z0.wrong.sum()),bad,pct(bad/total)])
    b.tab(['冻结方法','总数','无解','有效错判','两项合计','合计比例'],rows,
          'Independent mining sessions. Failure or wrong call, once per session.',
          ['Method','All','Failed','Wrong','Combined','Rate'],3,True)
    b.math('rₕ = (fₕ + 1) / (nₕ + 2)　　 πₕ = 0.25 pₕ + 0.75 pₕ rₕ / Σⱼ pⱼ rⱼ')
    b.p('p 是参考分布。保留四分之一原分布以免从未失败的小组被排除。每个格子不足 12 球时，从右向左合并条件，优先去掉机位与缺口。合并只影响估算的失败概率，不改变最终生成时的六位组合。')
    b.fig('02_mix','各条件同时出现的边际概率。定向组取三个独立提案的平均值，短线给出三个种子的最小与最大值。困难集在实验前另行指定。')
    b.note('六项概率不能相加。固定概率和静态分层来自设计，定向组只由开发失败决定。没有实拍失败样本，属于仿真基线驱动。')

    b.page('P4-A　 /　 对照设计','哪些参数允许从新增样本学习？')
    b.lead('固定相机投影、触地模型、物理求解器和优化步数。每个方法只拟合检测误差在拖影方向与垂直方向的偏差和方差。')
    b.h('对同一球的几十帧观测，合起来只算一份训练权重')
    b.p('对有效帧构造由拖影长度、方向、可见度和置信度组成的六维基函数。沿拖影和垂直拖影分别用岭回归拟合像素残差，再用去偏残差平方估计两个方向的方差。学习标签来自仿真像素质心。没有训练整幅图像检测器。')
    b.math('每帧权重 = 1 / 该父球的有效检测数　　 λ = 0.005')
    b.tab(['组别','如何使用新增标注','比较目的'],[
       ['Base','保留共同基础集','原始规模'],
       ['Random','按参考混合分布随机追加','增加样本量'],
       ['Stratified','在 64 格中循环等额追加','均衡覆盖条件'],
       ['Targeted','按开发失败率生成新父球','失败驱动采样'],
       ['NoUpdate','分配同一批定向球，保留基础参数','验证没有旁路变化']])
    b.p('接收规则只看公开帧。每台相机至少 4 次检测，公开校正时标在 −25 ms 前和 +25 ms 后各至少 4 次。与求解成功与否无关。各预算按预定顺序取嵌套前缀进行比较，不把同一条轨迹在不同预算中的多次使用当作独立样本。')
    b.p('相同方法在各面板接收同一会话。先锁定拟合参数，再用独立开发集确定诊断规则，另用每种子 2,000 个会话为每个模型重新计算共形阈值，最后才处理测试标签。')
    b.box(f'负对照逐球重算，在开发、校准和测试中核对 {num(audit["no_update_rows"])} 行。状态、协方差、评分和已生成的判罚文件与基础组一致。')

    b.page('P4-T　 /　 完整预算','同一批球，五种训练方式')
    for domain in VS:
        z=ordered(s[s.domain==domain],ARMS,'arm')
        b.h(LABEL[domain]+'测试，'+num(z.iloc[0].n)+' 个独立会话')
        rows=[[a.arm,num(a.valid),*[f(a[k],3) for k in ['edge_mean','edge_median','edge_rmse','edge_p95','edge_max']],pct(a.wrong_rate)] for _,a in z.iterrows()]
        b.tab(['方法','有效','均值','中位数','RMSE','P95','最大值','误判率'],rows,
              domain+' panel. Absolute contact-edge error in mm. Calls conditional on solver output.',
              ['Method','Valid','Mean','Median','RMSE','P95','Max','Wrong'],3,True)
    b.note('表中误差均为公共印记解码后的绝对边缘误差，单位 mm。有效时强制二元判罚。解算失败单列，未记为正确。完整中心、法向、触地时刻和各距离桶结果见同目录下的补充表和原始统计表。')
    q=pick(s,domain='Hard',arm='Targeted')
    b.p(f'困难集的定向组有 {int(q.invalid)} 个未解球，在另 {num(q.valid)} 个球上，首触球心法向绝对误差均值为 {f(q.normal_mean)} mm，触地时间绝对误差均值为 {f(q.time_mean,3)} ms。')
    b.box('重点看差值和不确定性。误差显示到小数点后三位用于复核配对差，不表示设备具有微米级分辨率。')

    b.page('样本量　 /　 按比例追加','基础标注量从 500 增至 4,000')
    b.fig('03_scaled','每种子追加基础样本量的 50%。横轴为共同基础父球数。四种方法的点在水平方向略微错开，显示各自有效集的 P95 与 95% 区间。')
    proportional=pair[(pair.curve=='scaled')&(pair.treatment=='Targeted')&(pair.reference=='Random')&(pair.comparison=='attempts')]
    def panel_lookup(df):return [[num(n),num(pick(bc,domain='Reference',method='Targeted',curve=df,comparison='attempts',base=n)['new']),
       *[ci(pick(pair,domain=dom,curve=df,comparison='attempts',base=n,treatment='Targeted',reference='Random'),'edge_p95_diff',3) for dom in VS]]
       for n in sorted(proportional.base.unique())]
    b.tab(['基础','新增','同分布差（mm）','困难集差（mm）'],panel_lookup('scaled'),
          'Targeted minus Random at one additional label per two base labels. Paired 95 percent intervals.',
          ['Base','Added','Reference P95 change','Hard P95 change'],tight=True)
    b.p('表中比较相同基础规模和相同新增标注量。不同预算共用测试输入。每个预算从同一标注池取前缀，横轴上的点彼此相关，因此不能把四次比较理解成四个新的独立研究。')
    b.note('统计区间对每次已训练模型作条件推断。训练波动另列三个种子结果。不能从有限重复推断所有未来训练的收益。')

    b.page('样本量　 /　 固定追加','固定追加 2,000 条，标注成本怎样算？')
    b.fig('04_fixed','固定追加量后，低预算组相对于基础集获得更多新样本。纵轴为印记边缘绝对误差 P95，误差棒给出分层会话自助区间。')
    b.tab(['基础','新增','同分布差（mm）','困难集差（mm）'],panel_lookup('fixed'),
         'Targeted minus Random at 2000 additional labels per seed. Paired 95 percent intervals.',
          ['Base','Added','Reference P95 change','Hard P95 change'],tight=True)
    costs=read(h/'labelled','costs')
    lab=costs[((costs.method=='Base')&(costs.attempts==4000))|((costs.method!='Base')&(costs.attempts==2000))]
    assert not lab.excluded.sum()
    b.p('生成轨迹全部通过公开帧检查。三个新增组在每个预算下的有效父球数都相同。按相同有效数量截取后的结果与相同尝试数完全重合，因而没有额外增加统计证据。')
    b.box('固定新增的对照在小基础集上额外使用了大量合成标签。图中两条曲线接近不能证明节省了标注。开发挖掘的标签也需要计入定向策略的总成本。')

    b.page('统计复核　 /　 种子与成本','不同种子是否给出一致的方向？')
    a=ps[(ps.treatment=='Targeted')&(ps.reference=='Random')&ps.domain.isin(VS)]
    rows=[[LABEL[q.domain],int(q.seed),num(q.both_valid),ci(q,'edge_p95_diff',3),f(q.edge_mean_diff,4)] for _,q in a.iterrows()]
    b.tab(['面板','随机种子','共同有效','P95 差及区间（mm）','均值差（mm）'],rows,
          'Paired Targeted minus Random changes by seed in mm.',['Set','Seed','Pairs','P95 change','Mean'],
          tight=True,engrows=[[aa.domain]+row[1:] for (_,aa),row in zip(a.iterrows(),rows)])
    b.p('主预算下，同分布和困难面板的 P95 差在不同种子中均出现过正值和负值。区间包含零只能说明本次证据不足，尚未做等效性试验。')
    b.h('三个种子合计用掉多少数据')
    actual=read(h/'models','fit_costs')
    cost=read(h/'mining','costs')
    rows=[]
    for arm in ARMS[:4]:
        q=lab[lab.method==arm];a=actual[actual.name==tags[arm]]
        rows.append([arm,num(q.attempts.sum()),num(q.labels.sum()),num(q.visible_frames.sum()),f(q.full_batch_seconds.sum()),f(a.training_s.sum())])
    b.tab(['标签池','生成轨迹','有效轨迹','可见帧','生成（s）','拟合（s）'],rows,
          'Label pool cost over three seeds. Each augmented fit also uses the common base.',
          ['Pool','Tried','Kept','Frames','Generate s','Fit s'],tight=True)
    b.p(f'此外，定向挖掘单独使用 {num(cost.n.sum())} 个开发会话，合计耗时 {f(cost.elapsed_s.sum())} s。新增训练组均使用共同基础集。表中统计的是本机合成数据与低维拟合时间，未包含真实人工标注或 UE 渲染成本。')
    b.note('每个父球的权重总和相同，按会话计算的有效样本量等于有效父球数。NoUpdate 复用定向标签池，额外训练使用量为零。')

    b.page('校准后比较　 /　 95% 目标','训练方式改变后，重新校准每个模型')
    b.fig('05_auto','主预算下，各组使用各自的 95% 边缘共形区间。竖线为固定模型与校准阈值后的 95% 会话自助区间。左右图的纵轴范围不同。')
    rows=[];eng=[]
    for domain in VS:
        for arm in ARMS[:4]:
            q=pick(cov,domain=domain,arm=arm,method='MahalanobisCP')
            e=pick(cov,domain=domain,arm=arm,method='EdgeCP')
            z=pick(w,domain=domain,arm=arm,policy='cp')
            line=[arm,pct(q.coverage),f(q.size_mean,1),pct(e.coverage),f(e.size_mean),pct(z.coverage),pct(z.risk,3)]
            rows.append([LABEL[domain]]+line);eng.append([domain]+line)
    b.tab(['面板','组别','位置','面积','边缘','全宽','自动率','风险'],rows,
          '95 percent CP. Eligible coverage, area (square mm), width (mm), automation and conditional risk.',
          ['Panel','Arm','XY','Area','Edge','Width','Auto','Risk'],[3,7],True,eng)
    b.p('位置和边缘为有效集覆盖率，面积以 mm² 计，全宽以 mm 计。两组的判罚难度与复核工作量差异远大于训练方案之间的差异。困难集即使区间覆盖率接近目标，也需要复核多数球。')
    b.note('原分布回归组重新生成观测，使用本阶段的混合分布校准阈值。因此它是一次域迁移检查。不能拿它替代前一阶段的同分布验证。')

    b.page('判罚负担　 /　 匹配自动率','把自动率强行提高会怎样？')
    a=matched[(matched.primary)&(matched.treatment=='Targeted')&(matched.reference=='Random')]
    u=pick(s,domain='Hard',arm='Targeted')
    b.lead(f'困难集的定向组最多只有 {pct(u.valid_rate)} 的球给出有效落点。超过这个比例的自动工作点无法观测，表中直接留为 NA。')
    rows=[];eng=[]
    for _,q in a[a.domain.isin(VS)].iterrows():
        line=[pct(q.target,0),pct(q.risk_left,3),pct(q.risk_right,3)]
        line+=[f(100*q['diff'],3),f(100*q.diff_lo,3),f(100*q.diff_hi,3)] if q.reachable else ['NA']*3
        rows.append([LABEL[q.domain]]+line);eng.append([q.domain]+line)
    b.tab(['面板','自动率','定向风险','随机风险','差值','下界','上界'],rows,
          'Risk among automatic calls. Differences and paired bounds in percentage points.',
          ['Panel','Auto','Targeted','Random','Diff','Lower','Upper'],5,True,eng)
    b.note('最后三列以百分点为单位。对相同会话在各自排序下重新取可达自动率，保留并列分数。零误判的自助差可以退化为零，仍应查看单侧误判上界。')
    h0=pick(w,domain='Hard',arm='Targeted',policy='cp')
    x0=pick(a,domain='Hard',target=.75)
    b.p(f'在预先确定的共形工作点，困难集自动判 {num(h0.auto)} 球，判错 {int(h0.wrong)} 球，风险为 {pct(h0.risk)}。若把自动率固定为 75%，定向组的风险变成 {pct(x0.risk_left)}。这个代价远大于定向和随机训练的差异。')
    b.h('回到原分布检查')
    z=ordered(s[s.domain=='Anchor'],ARMS[:4],'arm')
    b.tab(['组别','有效','边缘 P95（mm）','时间误差（ms）','二元错判'],[[q.arm,num(q.valid),ci(q,'edge_p95'),f(q.time_mean,3),pct(q.wrong_rate)] for _,q in z.iterrows()],tight=True)

    b.page('故障回放　 /　 事后诊断','求解失败集中在哪些条件？')
    b.fig('06_failures','定向组全预算。按前两台相机的间距、残余时差大小分组。小残差为 0 至 0.16 帧，大残差为 0.5 至 1 帧，方向随机。竖线为 Wilson 区间。')
    hit=pick(post,domain='Hard',narrow=1,offset=1)
    frow=pick(fail,domain='Hard',arm='Targeted')
    b.p(f'困难集共有 {int(u.invalid)} 个球求解失败，其中 {int(hit.invalid)} 个来自窄机位叠加大残差。错误码为入射初始化不合格的有 {int(frow.insufficient_incoming)} 个。逐球重算发现，初始触地时间超出允许范围的有 {int(pick(steps,domain="Hard",stage="time_outside").n)} 个，其余为弧线拟合或求根失败。')
    b.h('保留失败球，逐项替换测量值')
    rows=[]
    for domain in VS:
        j=pick(steps,domain=domain,stage='all')
        rows.append([LABEL[domain],int(j.n),int(j.time_recovered),int(j.pose_recovered),int(j.pixels_recovered),int(j.joint_recovered)])
    b.tab(['面板','失败','换时间','换相机','换质心','三项一起'],rows,tight=True)
    j=pick(steps,domain='Hard',stage='all')
    b.box(f'数字为恢复求解的球数。单独换成真实曝光时间，可恢复困难集全部失败球，恢复后的边缘误差 P95 为 {f(j.time_edge_p95)} mm。求解成功和位置准确是两项不同的检查。')
    b.note('只对已失败球作封存后的解释性重放。时间对照同时固定真实时钟，不继续估计时差。该试验没有为部署提供真时间，也未用于修改训练方案。')

    b.page('残差门槛　 /　 训练决策','没有触发额外残差网络')
    b.fig('07_gate','三个独立开发场次的有符号平均误差。竖线为种子内会话 99% 区间。虚线为预设的 ±1 mm 实际效应门槛。')
    b.p('另用每种子 1,000 个开发会话。替换为真相机和真时间，固定接触参数，不注入系统检测偏置并关掉学习偏差修正，保留随机定位误差和遮挡。另查清除定位噪声的数值对照。')
    rows=[]
    for group,lab in [('all','全体'),('below30','低于 30 m/s'),('at_least30','至少 30 m/s')]:
        for ax,title in [('signed_normal','底线法向'),('incoming_direction','沿来球方向')]:
            m=d[(d.condition=='controlled')&(d.group==group)&(d.axis==ax)]
            rows.append([lab,title,*[f(v0,3) for v0 in m['mean']]])
    b.tab(['开发组','残差方向','732601','732602','732603'],rows,tight=True)
    b.p('数值为各组首触水平误差在指定方向的有符号均值，单位 mm。只有同一行三个种子方向一致、99% 区间均排除零、均值绝对值均超过 1 mm 才增加网络对照。')
    b.box('本轮各项都没有达到门槛。结论限于这些合成条件下尚未观察到超过门槛的重复方向残差。低于阈值的偏差、真实检测器的拖影偏差和真实接触的未建模效应仍待确认。')

    b.page('交接验收　 /　 后续试验','优先补齐哪一类实测证据？')
    u0=parse(run/'handoff/ue_verified.json')
    board=read(run/'docs','board_projection')
    b.h('01　先确认两台相机记录的是同一时刻')
    b.p('在靠近底线的共视区域记录多次公共时标，分别保存帧号、原始时间戳、曝光起止、同步修正量和独立验证信号。保留跳变前后完整片段，分开验证固定偏移与掉帧。')
    b.h('02　大板验证位置，近景验证真实球印')
    b.p(f'原 25 mm 格子在瞄准点正对光轴时约占 3.06 px。若竖直放板，模拟双目下最小投影为 {f(board[board.mm==25].min_pitch_px.min())} px。200 mm 方格的最小值为 {f(board[board.mm==200].min_pitch_px.min())} px。先试拍并实量板面，再决定最终尺寸。')
    b.p('另用近景高速视角与独立印记参考，记录首次触地、接触结束与实际压线边缘。如果印记不可见，标明参考缺失。使用同一套球印模型自产生的标签无法验证其材料假设。')
    b.h('03　在 UE 中检查困难镜头')
    b.p(f'已生成 64 条镜头计划并对 {num(u0["frames"])} 帧重新投影。独立读取 UE 姿态、镜头畸变与曝光节点后的质心最大数值差为 {u0["max_px"]:.3g} px。实际渲染效果和真实传感器尚未验证。')
    b.tab(['用途','文件'],[
       ['分布、镜头与曝光','docs/ue_hard_sample_manifest.json'],
       ['批量导出','scripts/export_ue_batch.py'],
       ['实拍清单与现场记录','docs/real_capture_checklist.md'],
       ['输入约定','docs/data_bridge.md'],
       ['逐球结果复核','phase4/audit/verification.json']])
    b.note(f'本阶段独立核验 {num(audit["session_ids"])} 个会话编号和 {num(audit["scored_rows"])} 行评分。相同父球在模型间复用只用于配对比较，不能把评分行数当作样本量。')
    b.write()
    supplement(b,[
       ('Budget curves. Conditional edge P95 in mm, CP coverage, mean area and auto risk',
       ['Panel','Curve','Method','Base','New','P95','Edge CP','Area','Auto','Risk'],
       [[q.domain,q.curve,q.method,int(q.base),int(q['new']),f(q.edge_p95,3),pct(q.edge_coverage),f(q.pos_area,1),
         pct(q.auto_share),pct(q.auto_risk,3)] for _,q in bc[bc.comparison=='attempts'].iterrows()]),
       ('Paired changes at 4000 plus 2000. Edge mm, size in mm and risk in proportion',
       ['Panel','Arm','Control','Common','Edge P95 delta CI','Width diff','Risk diff'],
       [[q.domain,q.treatment,q.reference,int(q.both_valid),ci(q,'edge_p95_diff',3),f(q.edge_size_diff,3),f(q.auto_risk_diff,5)] for _,q in pair[pair.primary].iterrows()]),
       ('Independent sampling cells. Pooled counts include the background mixture. Bits ordered per manifest',
       ['Seed','Cell','n','Wrong/failed','Prefix','Smooth','p','Targeted'],
       [[q.seed,str(int(q.cell)).zfill(6),int(q.n),int(q.failed),int(q.kept_bits),f(q.smooth,4),f(q.reference,5),f(q.targeted,5)] for _,q in mine.iterrows()]),
       ('Individual signed means and 99 percent intervals in mm on independent development sessions',
       ['Seed','Case','Group','Axis','Valid','Mean and CI'],
       [[q.seed,q.condition,q.group,q.axis,int(q.valid),ci(q,"mean",3)] for _,q in d.rename(columns={'lo':'mean_lo','hi':'mean_hi'}).iterrows()])])


if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
