"""Pages for the Phase 1 report. Numerical claims bind to sealed tables, logs and sample files."""
import base64
import html
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.storage import parse,digest
from src.contracts.io import dump
from .tables import fmt
from .plots import RATES


def table(headers,rows,style='',hits=(),dividers=()):
    esc = lambda a: html.escape(str(a))
    parts = [f'<table class="{style}"><thead><tr>',''.join('<th>'+esc(s)+'</th>' for s in headers),
             '</tr></thead><tbody>']
    for j,row in enumerate(rows):
        assert len(row)==len(headers)
        kind = 'hit' if j in hits else 'divider' if j in dividers else ''
        parts += [f'<tr class="{kind}">',''.join('<td>'+esc(s)+'</td>' for s in row),'</tr>']
    return ''.join(parts)+'</tbody></table>'


def note(s):
    return '<blockquote>'+s+'</blockquote>'


def head(s):
    return '<h2>'+s+'</h2>'


def para(s,cl=''):
    return f'<p class="{cl}">'+s+'</p>'


def stats(*items):
    return '<div class="statline">'+''.join(f'<div><strong>{a}</strong><span>{b}</span></div>' for a,b in items)+'</div>'


def interval(r,k='D_median'):
    return fmt(r[k])+' ['+fmt(r[k+'_lo'])+', '+fmt(r[k+'_hi'])+']'


def refs(title,url):
    return f'<a href="{url}">{title}</a>'


def render(root,out,df,ds):
    summary = df.set_index('score')
    repeats = pd.read_csv(root/'tables/per_seed.csv')
    dtab = ds[ds['repeat']=='pooled'].set_index(['score','target','bin_mm']).sort_index()
    main = df[(df.panel=='main')&(df.sigma_px==1)&(df.method=='index')]
    base = parse(root/'resolved.json')
    g = parse(root/'gate/sanity.json')
    unit = parse(root/'accepted.json')['unit_count']
    comp = parse(root/'complete.json')
    data = parse(root/'log/03_generate.json')['counts']
    report = parse(root/'log/06_aggregate.json')['counts']
    stage = [parse(f) for f in sorted((root/'log').glob('0*.json'))]
    obs = parse(root/'gate/example/private/truth.json')
    actual = pd.DataFrame(obs['actual'])
    tr = pd.read_parquet(root/'private/events.parquet')
    runtime = pd.DataFrame(parse(root/'predictions/runtime.json'))
    gap = 1000*(tr.x_m-tr.edge_m)
    n = int(data['parents'])
    N = f'{n:,}'
    plan = base['planned_per_root']
    num_boot = f"{plan['cluster_bootstrap']:,}"
    cases = f"{parse(root/'log/05_score.json')['counts']['rows']:,}"
    gates = g['per_field_max']
    day = comp['completed_utc'].split('T')[0]
    pages = []
    num = lambda f,slot=3,mode='index',sigma=1,panel='main':summary.loc[f'{panel}_{f}_{sigma}_{slot}_{mode}']
    dec = lambda f,slot=3,mode='index',sigma=1,target='swept',part='all':dtab.loc[
        (f'main_{f}_{sigma}_{slot}_{mode}',target,part)]
    def add(chapter,title,*body):
        pages.append((chapter,title,''.join(body)))
    def fig(stem,caption):
        raw = (out/'figures'/(stem+'.svg')).read_bytes()
        src = base64.b64encode(raw).decode()
        return (f'<figure><img alt="{html.escape(caption)}" src="data:image/svg+xml;base64,{src}">'
                f'<figcaption><b>图 {int(stem[:2])}</b>{caption}</figcaption></figure>')
    def seq(k,slot=3,mode='index',sigma=1,panel='main',places=2):
        return '、'.join(fmt(num(f,slot,mode,sigma,panel)[k],places) for f in RATES)
    assert df.valid.eq(n).all()
    right = '基于多目视觉的网球电子裁判与智能分析系统'
    r = num(120)
    add('中期对照摘要','双目相差一帧，预测落点移动多少？',
        para(f'对同一批 <b>{N} 条</b>底线轨迹，将 B 机的真实曝光推迟一帧，仍按同帧号外推。'+
             f'60、120、240 fps 下，球心落点相对同步组的水平位移中位数分别为 <b>{seq("D_median")} mm</b>。','lead'),
        table(['帧率','一帧 ms','同步误差','错帧误差','位置位移 D [95% CI]','法向位移 Dn'],
              [[f'{f} fps',fmt(num(f).delay_ms,4),fmt(num(f,0).xy_median),fmt(num(f).xy_median),
                interval(num(f)),fmt(num(f).Dn_median)] for f in RATES],'tall',hits=[1]),
        para('误差、D 与 Dn 均为中位数，单位 mm。误差以首次触地球心投影真值为参照。D 与 Dn 逐球比较两次预测，Dn 取垂直底线方向的绝对值。','muted'),
        fig('01_displacement','按帧号处理 B 机错位曝光。横轴为相差帧数。误差棒和浅色带为配对 95% 区间。'),
        head('一帧的影响取决于实际时间差'),
        para('把三档帧率的真实时差都固定为 8 ms，水平位移中位数依次为 <b>'+
             seq('D_median',panel='milliseconds')+' mm</b>。提高帧率能缩短一帧的时长。同样的毫秒偏差仍需独立控制。'),
        para(f'在 120 fps 下，位置移动 {fmt(r.D_median)} mm，垂直底线方向移动 {fmt(r.Dn_median)} mm。相对真值的逐球水平误差增量中位数为 {fmt(r.delta_median)} mm，95% 区间为 {fmt(r.delta_median_lo)} 至 {fmt(r.delta_median_hi)} mm。'),
        note('条件为合成双目、精确标定、长 100 ms 的触地前采样窗、重力外推、每轴 1 px 独立噪声。移动曝光也改变了最后一次观测距触地的时间。这组结果仅适用于本实验设置，不代表实拍精度。'),
        para(f'三组独立种子，每组 {plan["p1_sync_parents"]:,} 球。区间基于 {num_boot} 次配对 bootstrap。运行记录 <code>{root.name}</code>。','muted'))

    add('方案与数据','如何分离曝光错位与时钟误差',
        para('所有处理共享同一批入射状态和噪声。A 机最后一次曝光为时刻零，B 机相对 A 的曝光延迟用 r/f 秒表示。表中给出正式输入的毫秒值。','lead'),
        table(['帧率','每机帧数','0 帧','0.25 帧','0.5 帧','1 帧'],
              [[str(f)+' fps',num(f).frames_per_camera,*[fmt(num(f,k).delay_ms,4) for k in range(4)]] for f in RATES],'tall'),
        head('三组条件使用同一重力外推方法 L0'),
        table(['实验条件','真实曝光与推断输入','能够回答的问题'],[
            ['S-index','只让 B 晚曝光，仍向两机传递 A 的时刻','按相同帧号配对会带来多大偏移'],
            ['S-known','与 S-index 共享同一份像素，输入正确的两机时刻','已知时间后，单纯改变采样相位的影响'],
            ['T-tag','两机保持同步，像素固定，仅把 B 的时间标签提前 r/f','时钟标签错误本身的影响']],'words'),
        para('当 B 晚曝光或时间标签提前时，S-index 和 T-tag 的真实时刻均晚于所用时刻。S-known 是真时间对照。三者均以相同噪声、相同帧率和相同窗口的零时差组为参照。不能把两种效应相加。'),
        head('保持不变的实验条件'),
        table(['要素','正式设置'],[
            ['机位','世界原点为目标底线外沿中点。A 在 (6, −6, 4) m，B 在 (6, 6, 4) m，瞄准 (−1, 0, 0.7) m。焦距 1,200 px，画幅 1,920 × 1,080。'],
            ['场地与球','x 正向朝场外，y 沿底线，z 向上。半径 33.5 mm。球心 x 均匀分布于 ±150 mm，y 于 ±3 m。远离边角。'],
            ['轨迹','入射速度分量分别在 [12, 28]、[−5, 5]、[−9, −4] m/s 独立均匀抽样。首触在 A 末帧后 25 至 33.33 ms。'],
            ['观察窗','A 在闭区间 [−100, 0] ms 等间隔采样。像素噪声每轴 0 或 1 px。跨帧率共用相同名义触发的噪声。移动 B 曝光时，噪声跟随该次触发。'],
            ['固定读出','使用原版重力模型的六维线性拟合，以 SVD 解位置和速度，下降根给出首触。仅传入触地前的有效观测。对照不调用后续联合优化。']],'words'),
        note(f'每一球在全部条件中保持同一标识。{data["conditions"]} 个条件与三个读出展开为 {report["cells"]} 行合并统计。{cases} 条逐球评分记录仍只代表 {N} 个独立目标。'))

    steps = pd.read_csv(root/'gate/drag.csv')
    add('数值验收','自检通过后才生成正式轨迹',
        stats((f'{unit}/{unit}','单元测试通过'),(f'{g["matched_valid"]:,}','理想恢复有效次数'),
              (str(g['derivative_blocks']),'导数检查组数')),
        para(f'自检使用 {g["independent_parents"]} 个独立会话，三组种子分别生成 {plan["p1_sensor_sanity_parents"]} 球。自检与正式样本的角色和面板编号不同，旧 A1 轨迹没有参与。','lead'),
        table(['检验','实际最大偏差','判读'],[
            ['无噪声同步恢复',f'{g["sync_xy_max_mm"]:.3e} mm','球心水平误差'],
            ['所有已知时刻',f'{gates["max_xy_mm"]:.3e} mm',f'{g["matched_valid"]:,} / {g["matched_reads"]:,} 有效'],
            ['匹配印记映射',f'{gates["max_edge_mm"]:.3e} mm','最内侧边缘'],
            ['首触时刻',f'{gates["max_time_ms"]:.3e} ms','已知时刻，匹配模型'],
            ['阻力飞行起点反求',f'{g["launch_xy_max_mm"]:.3e} mm','从入射起点重新求首次触地事件'],
            ['印记边缘稠密对照',f'{g["contact_max_vs_dense_mm"]:.3e} mm',f'每球 {g["contact_scan_intervals"]:,} 个时间区间'],
            ['跨触地曝光',f'{g["shutter_max_vs_dense_px"]:.3e} px','与 4,096 子区间中点积分对照']],'tall'),
        head('步长收敛与有限差分'),
        table(['RK4 步长 ms','会话数','最大三维位置差 mm','位置差 RMSE mm'],
              [[fmt(x.step_ms,5),x.n,f'{x.max_mm:.3e}',f'{x.rmse_mm:.3e}'] for x in steps.itertuples()]),
        para('带阻力的触地前批量轨迹采用四阶 Runge–Kutta 与三次 Hermite 插值。参考解由独立的自适应 DOP853 积分器计算。两者复用同一物理方程，可以检验数值实现，无法验证空气动力参数。'),
        para(f'投影、五参数畸变、左乘姿态扰动、曝光时刻及接触路径速度共 {g["derivative_checks"]} 个步长检查。每组检查坐标方向和随机方向。相邻两档步长须同时满足绝对容差 10⁻⁷ 加相对容差 10⁻⁵。各组最佳步长中最差的容差比为 {g["derivative_worst_best_ratio"]:.4f}，小于 1。'),
        note('理想恢复门槛为逐球最大水平误差严格小于 0.1 mm，并且全部有效。该结论限定在模型匹配、标定准确、观测时间正确的条件下。实际测量与模型失配均需单独评估。'))

    add('主结果　/　位移','三种“一帧影响”分别有多大',
        para('下表为 S-index、每轴 1 px。先在同一条轨迹上做成对计算，再取中位数。方括号为 95% 配对百分位区间，距离均为 mm。','lead'),
        table(['fps','帧差','水平位移 D','法向绝对位移 Dn','水平误差变化 Δe'],
              [[q.fps,fmt(q.frames_B),interval(q),interval(q,'Dn_median'),interval(q,'delta_median')] for _,q in main.iterrows()],
              'tall',hits=[3,7,11],dividers=[4,8]),
        head('同一个条件下，这三个量为何不同'),
        para('记 q 为真实首次触地球心投影，p₀ 和 pᵣ 分别为同步与错位后的估计。n 为垂直底线、指向场外的单位向量。'),
        '<div class="formula">D = ‖pᵣ − p₀‖₂　　 Dn = |nᵀ(pᵣ − p₀)|　　 Δe = ‖pᵣ − q‖₂ − ‖p₀ − q‖₂</div>',
        para('D 描述判罚图上点的位置改变，Dn 描述朝边界法线方向移动的绝对值。Δe 描述相对真实落点的误差增减，可为负。上表零帧组与自身比较，D 等于零，同步读出仍有像素噪声带来的误差。'),
        head('三个独立重复的一帧结果'),
        table(['帧率',*[f'种子 {s}' for s in base['independence']['roots']],'合并 D'],
            [[f'{f} fps',*[fmt(v) for v in repeats[(repeats.panel=='main')&(repeats.fps==f)&
              (repeats.slot==3)&(repeats.sigma_px==1)&(repeats.method=='index')].sort_values('repeat').D_median],
              fmt(num(f).D_median)] for f in RATES]),
        para('种子列为各次重复的 D 中位数，单位 mm。合并列由全部逐球记录计算。','muted'))

    add('主结果　/　精度','误差分布与触地时间',
        para('每轴 1 px，B 机物理曝光推迟，按帧号外推。水平误差是首触球心投影相对真值的欧氏距离。最后两列为法向绝对误差均值和首触时刻绝对误差均值。','lead'),
        table(['fps','帧差','Mean','Median','RMSE','P95','Max','法向 MAE','时间 MAE'],
            [[q.fps,fmt(q.frames_B),*[fmt(q[k]) for k in ['xy_mean','xy_median','xy_rmse','xy_p95','xy_max','normal_mean']],
              fmt(q.time_mean,3)] for _,q in main.iterrows()],'tall',hits=[3,7,11],dividers=[4,8]),
        para(f'距离单位 mm，时间单位 ms。每行有效样本数 {int(main.valid.min()):,}。同一球跨条件配对。完整表还给出沿线、印记、入射速度及推算离地速度的分布。','muted'),
        head('尾部误差大于典型误差'),
        para(f'120 fps 相差一帧时，水平误差中位数为 {fmt(r.xy_median)} mm，P95 为 {fmt(r.xy_p95)} mm，最大为 {fmt(r.xy_max)} mm。与同步相比，两个经验 P95 相差 {interval(r,"xy_p95_diff")} mm。这个差的含义与逐球误差变化的 P95 不同。'),
        head('有符号平均偏差可能掩盖相反方向的错误'),
        table(['帧率','法向平均偏差 mm','法向 MAE mm','沿线 MAE mm','时刻平均偏差 ms'],
              [[str(f)+' fps',fmt(num(f).normal_bias),fmt(num(f).normal_mean),fmt(num(f).along_mean),
                fmt(num(f).time_bias,3)] for f in RATES]),
        note('正法向误差朝场外，负值朝场内。以上三行均为错位一帧。若不同入射角的偏差方向不同，仅看有符号平均值会抵消一部分错误。'))

    add('主结果　/　时间语义','同样的时间差，像素是否也改变',
        para('图中每个点为水平误差中位数。上排为无像素噪声，下排为每轴 1 px。移动 B 后，分别按索引和已知时间读出。标签错误组复用同步图像。','lead'),
        fig('02_clock_controls','三种时钟处理。误差棒为 95% 配对重采样区间，曲线重叠处可查数值表。橙色曲线使用已知时间，没有估计相机时差。'),
        head('一帧、1 px 时的中位误差和校时收益'),
        table(['帧率','同步','S-index','S-known','T-tag','逐球校时改善 [95% CI]'],
               [[f'{f} fps',fmt(num(f,0).xy_median),fmt(num(f).xy_median),fmt(num(f,3,'known').xy_median),
                 fmt(num(f,3,'tag').xy_median),interval(num(f),'delta_timed_median')] for f in RATES]),
        para('各项均为 mm。最后一列对同一错位像素逐球计算 S-index 误差减 S-known 误差。该量表示在这套读出下给出完全正确时刻的收益。'),
        para(f'120 fps 下，同步组最后一次曝光距首触的中位间隔为 {fmt(num(120,0).forecast_median)} ms，移动 B 一帧后变为 {fmt(r.forecast_median)} ms。仅修改标签时保留原间隔。'),
        note('已知时刻组在部分条件下优于同步组。它可能受更短外推间隔与不同观测几何共同影响，不能据此建议故意让相机异步。纯标签错误也不等同于相机物理错位。'))

    zero = dec(120,0,'index',0,'center_as_edge')
    nearzero = dec(120,0,'index',0,'center_as_edge','[0,5)')
    event = obs['event']
    b = base['controls']['synthetic_reference']
    itf = refs('ITF ELC v28 §7.5.1.4','https://www.itftennis.com/media/14686/elc-evaluation-procedures-v28-june-2025.pdf#page=15')
    add('判罚对象　/　模型边界','球心与接触边缘不能互换',
        para('目标底线外沿为 x = 0，场内方向为负。首次触地球心高为 R。接触期间将具有压缩和位移的瞬时椭圆取并集。对单条底线，取并集中最靠内的点至外沿的有符号法向距离 d。','lead'),
        fig('03_contact','自检会话中的一球。左图展示瞬时椭圆和球心轨迹，右图带状区域显示接触范围的变化。'),
        para(f'该球初触投影 x 为 {fmt(1000*event["contact_center_m"][0])} mm，最内侧边缘为 {fmt(1000*event["edge_m"])} mm，在初触后 {fmt(1000*(event["edge_at_s"]-event["contact_s"]),3)} ms 达到。即使离地球心已越过线，触及场内仍判 IN。'),
        head('合成判罚如何形成'),
        para('以 c(s) 表示瞬时印记中心，L(s) 将单位圆映射为椭圆，s 为归一化接触时间。沿外法向 n 取最小支撑值，底线外沿的截距 b 为 0。d ≤ 0 判 IN。边角另验是否存在同一接触点进入合法多边形。'),
        '<div class="formula">d = min<sub>0 ≤ s ≤ 1</sub> { nᵀ c(s) − b − ‖L(s)ᵀ n‖₂ }</div>',
        para(f'主面板固定接触 {b["contact_ms"]} ms、恢复系数 {b["normal_restitution"]}、摩擦系数 {b["impact_friction"]}，半轴基于 √(2Rδ−δ²)，δ 为瞬时压缩量。估计端只用估计首触点、入射速度和固定名义参数。离地速度也为映射值。'),
        para(f'全部 {N} 球中，球心 x 与最内侧边缘 d 的差值中位数为 {fmt(gap.median())} mm。无噪声同步时，直接用球心判罚会将 {int(zero.wrong)} 球从 IN 判为 OUT，占 {fmt(zero.error_pct)}%。其中 {int(nearzero.wrong)} 球距线不足 5 mm。'),
        note(f'{itf} 规定了测量参照。椭圆形变和接触参数是研究假设。共享映射仅用于量化误差传递，真实接触范围须由独立标定的高速近景影像核验。'))

    p8 = [('index',0,'同步'),('index',3,'忽略一帧'),('known',3,'已知时刻')]
    labels = ['[0,5)','[5,20)','[20,50]','(50,100]','(100,inf)']
    near = dec(120,3,'index',1,'swept','[0,5)')
    misses = {}
    for choice in ('0_index','3_index','3_known'):
        score = pd.read_parquet(root/'scored'/('main_120_1_'+choice+'.parquet'))
        tol = base['study']['event_zero_m']*1000
        bad = (abs(score.d_mm)<5)&((score.d_mm<=tol)!=(score.dhat_mm<=tol))
        misses[choice] = set(score.loc[bad,'parent_id'])
    assert len(misses["0_index"])==len(misses["3_index"])
    common = len(misses['0_index'] & misses['3_index'])
    changed = len(misses['0_index'] ^ misses['3_index'])
    add('判罚对象　/　近线误差','真正靠线的球有多少判错',
        para('以下按合成真值 |d| 分桶，误判率的分母为各桶可判球数。同步、移动一帧按帧号处理、移动一帧给定真实时刻三组均使用 1 px 噪声。','lead'),
        fig('04_near_line','每个符号为该桶的合成误判率，误差棒为 Wilson 95% 区间。处在相同距离桶的点左右略微错开，以便阅读。'),
        head('各档错误率与分母'),
        table(['fps','时钟处理','不足 5','5–20','20–50','50–100','超过 100','全部'],
             [[f,label,*[fmt(dec(f,j,m,1,'swept',k).error_pct)+'%' for k in [*labels,'all']]]
                  for f in RATES for m,j,label in p8],'tight',hits=[1,4,7],dividers=[3,6]),
        para('距离单位 mm。各桶依次有 '+ '、'.join(f'{int(dec(120,3,"index",1,"swept",k).n):,}' for k in labels)+
             ' 球。按 [0,5)、[5,20)、[20,50]、(50,100]、(100,∞) 切分。各方法共享同一批球。','muted'),
        para(f'120 fps、相差一帧未校时时，总体误判率为 {fmt(r.swept_error_pct)}%。距线不足 5 mm 的 {int(near.n)} 球中有 {int(near.wrong)} 球判错，误判率 {fmt(near.error_pct)}%，Wilson 95% 区间为 {fmt(near.wilson_low_pct)}% 至 {fmt(near.wilson_high_pct)}%。'),
        note(f'补充逐球核对显示，120 fps 最窄桶的同步组与忽略时差组的错误数均为 {len(misses["0_index"])}。仅 {common} 球为共同错例，有 {changed} 球的判定发生变化。相同误判率不能说明两组判定一致。'))

    add('敏感性检查　/　P1-X','同一帧差与同一时间差',
        para('固定帧差时，帧率越高，一帧占用的毫秒数越少。固定毫秒数后，三档帧率的位移曲线接近重合。两种比较回答的问题不同。','lead'),
        fig('05_sensitivity','上排为位移，下排为相对真值的水平误差。前三幅使用 1 px 噪声并按帧号读出。右下图使用无噪声、真实曝光时刻。各点表示中位数及 95% 区间。'),
        head('固定毫秒差下的水平位移 D'),
        table(['帧率','0 ms','2 ms','4 ms','8 ms'],
              [[str(f)+' fps',*[interval(num(f,k,panel='milliseconds')) for k in range(4)]] for f in RATES],'tight'),
        para('数值为水平位移中位数及其 95% 区间，单位 mm。固定毫秒数组的触发窗口与主实验相同。0 ms 表示位移参照。'),
        para(f'让 B 机提前一帧，三档帧率的 D 依次为 {seq("D_median",panel="negative")} mm。推迟一帧时为 {seq("D_median")} mm。位移为非负长度，无法反映是朝场内还是朝场外。'),
        note('固定时差 8 ms 的结果支持在设备验收中直接记录曝光中点的绝对时间差。仅记录帧号差会混淆不同帧率的同步水平。'))

    add('敏感性检查　/　P1-X','窗口长度与模型失配',
        head('固定 8 帧时，提高帧率也会缩短观察时间'),
        table(['帧率','窗口','帧数','时长 ms','同步误差','错帧误差','已知时刻','错帧 P95'],
              [[f'{f} fps',title,num(f,panel=p).frames_per_camera,fmt(num(f,panel=p).span_ms),
                fmt(num(f,0,panel=p).xy_median),fmt(num(f,panel=p).xy_median),
                fmt(num(f,mode='known',panel=p).xy_median),fmt(num(f,panel=p).xy_p95)]
               for f in RATES for p,title in [('main','定时长'),('eight','定帧数')]],'tall',dividers=[2,4]),
        para('每轴 1 px。错帧组为 B 晚一帧，误差均为距真值的水平距离，单位 mm。除最后一列外均为中位数。已知时刻组保留错位像素，传入准确时刻。','muted'),
        para(f'240 fps 时，固定 8 帧的跨度只有 {fmt(num(240,panel="eight").span_ms)} ms。此时已知时刻组的中位误差为 {fmt(num(240,mode="known",panel="eight").xy_median)} mm，固定 100 ms 时为 {fmt(num(240,mode="known").xy_median)} mm。调整帧率应同时说明保留的轨迹时长。'),
        head('只改变真实飞行的空气阻力'),
        para(f'固定球心首触位置、入射速度和时刻，从事件向前回推飞行。真值使用空气密度 {b["air_density_kgpm3"]:.2f} kg/m³、质量 {b["mass_kg"]*1000:.1f} g、二次阻力系数 {b["drag_cd"]}。读出仍使用纯重力。下表无像素噪声，并传入真实时刻。'),
        table(['帧率','同步误差','错位误差','错位 P95','法向 MAE','时刻偏差 ms'],
              [[f'{f} fps',fmt(num(f,0,'known',0,'drag').xy_median),fmt(num(f,3,'known',0,'drag').xy_median),
                fmt(num(f,3,'known',0,'drag').xy_p95),fmt(num(f,3,'known',0,'drag').normal_mean),
                fmt(num(f,3,'known',0,'drag').time_bias,3)] for f in RATES],'tall'),
        para('前三个误差列和法向 MAE 为 mm，前两列取中位数。错位为 B 机晚一帧。负的时刻偏差表示预测过早。','muted'),
        note('这里特意让生成与读出模型不一致，可见的系统偏移不属于理想几何验收。该对照只检验一个阻力系数和固定重力外推的组合。没有比较后续物理优化算法。'))

    statuses = actual.status.value_counts()
    add('四机样例　/　P1-D','哪些帧可用于后续重建',
        para('独立自检会话包含 A、B、C、D 四台相机。分开记录物理曝光时刻、公开名义时刻和帧可用性。A 为参考机，固定时差为零，仍可有单帧抖动。','lead'),
        fig('06_sensor','四机样例。浅色竖带表示首触至离地的真实时间窗，横轴为各机公开名义时刻。上图为真实时刻减名义时刻，下图按私有原因码标注。'),
        table(['相机','曝光 ms','相位 ms','固定时差 ms','检测有效','遮挡','漏检','掉帧'],
              [[c,fmt(d['exposure_s']*1e3,3),fmt(d['phase_s']*1e3,3),fmt(d['residual_s']*1e3,3),
                *[int(((actual.camera_id==c)&(actual.status==k)).sum()) for k in ('visible','occluded','missed','dropped')]]
                 for c,d in obs['clocks'].items()]),
        para(f'本例共有 {len(actual)} 条帧记录，检测有效 {int(statuses["visible"])} 条。B 在选定时间段全遮挡，C 有一段部分遮挡，D 设一条掉帧。另有独立随机漏检。该例仅用于验证接口，无法估计检测召回率。'),
        head('从 Python 到渲染和实拍'),
        para('曝光区间在首触、离地和遮挡端点处切开做数值积分。沿拖影方向增加定位方差。公开检测只保留带噪可靠性代理与可用状态，精确噪声、遮挡量和真时钟另存。'),
        para('UE 渲染清单保存厘米制姿态、接触节点、曝光子帧与权重。实拍接口保留原始整型时间戳和有理时基。均完成数据层测试。尚无 UE 渲染或真实高速相机验证。'))

    stages = ['单元测试','数值门槛','生成与封存','盲读预测','连接真值评分','重采样与汇总']
    runtime_rows = [[label,fmt(q['elapsed_s']),q['start_utc'][11:19],q['end_utc'][11:19]] for label,q in zip(stages,stage)]
    q50,q95 = np.quantile(runtime.solver_s*1000,[.50,.95])
    io50,io95 = np.quantile(runtime.read_fit_write_s*1000,[.50,.95])
    env = parse(root/'environment.json')
    audit = parse(root/'verified_numerical.json') if (root/'verified_numerical.json').exists() else None
    add('审计记录　/　可复现性','从样本到统计表的证据',
        para(f'运行标识 <code>{root.name}</code>。配置和计算核心提前存入运行快照。以下为本次日志记录的阶段时长。文件写入与哈希检查使其不能直接换算为单球现场延迟。','lead'),
        table(['阶段','用时 s','开始 UTC','结束 UTC'],runtime_rows),
        para(f'本机 Python {env["python"].split()[0]}，NumPy {env["deps"]["numpy"]["actual"]}，SciPy {env["deps"]["scipy"]["actual"]}。数值库单线程。{len(runtime)} 个不同读出任务，每个批次 {N} 球。每批核心耗时 P50 / P95 为 {fmt(q50)} / {fmt(q95)} ms，含读写为 {fmt(io50)} / {fmt(io95)} ms。无检测器耗时和现场等待。'),
        head('如何防止数据泄漏与重复计数'),
        para(f'先固定独立会话和回合，再生成父轨迹。各时差变体共用匿名父标识。生成 {data["unique_inputs"]} 份不同的像素张量。读出子进程仅接收公开输入目录和输出位置。预测先落盘并生成摘要，再由评分器连接真实触地事件。'),
        para(f'主表覆盖 {report["cells"]} 个设置与读出组合，每行均有 {int(df.valid.min()):,} 个有效样本。分种子表有 {report["per_seed"]:,} 行。失败计数保留全部组合，不将缺测当成零误差。正式对照刻意不加遮挡，不能据此推断遮挡鲁棒性。'),
        para((f'独立复算核验 {audit["paired_rows"]:,} 条成对记录、{audit["rechecked_bin_rows"]:,} 行合并分桶。用另一种最小二乘实现抽查 {audit["lstsq_checks"]} 次，位置最大差 {audit["max_lstsq_disagreement_mm"]:.3e} mm。三个一帧主区间用直接重抽法交叉检查。')
             if audit else '独立核验命令见 README。完整逐帧输入、读出和评分保留在本地运行目录。'),
        head('结果索引'),
        table(['路径','证据'],[
            ['gate/','单元测试后的理想恢复、稠密参考与四机样例'],
            ['input/ · private/','匿名输入张量、私有参数、会话划分、触地真值'],
            ['predictions/ · scored/','每次预测、重投影残差和按球配对结果'],
            ['tables/','全量分布、种子、分桶和失败数'],
            ['report/','论文插图、可粘贴主表和离线报告']],'words tight'),
        para('预测清单 SHA-256 为 <code>'+comp['numerical_results']['predictions']+'</code>。','muted'))

    rules = refs('ITF Rules of Tennis 2026，第 1、12 条及附录 I','https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf')
    cross = refs('Cross，The footprint of a tennis ball，2014','https://doi.org/10.1007/s12283-014-0159-x')
    drag = refs('Cross 与 Lindsey，Measurements of drag and lift on tennis balls in flight','https://doi.org/10.1007/s12283-013-0144-9')
    cv = refs('OpenCV 相机标定与三维重建','https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html')
    ue = refs('Epic 坐标与空间约定','https://dev.epicgames.com/documentation/en-us/unreal-engine/coordinate-system-and-spaces-in-unreal-engine')
    add('研究边界　/　资料','哪些结论可以用于阶段报告',
        head('可以据实表述'),
        para(f'在给定双机基线、球速和 1 px 位置噪声下，120 fps 的 B 机晚曝光一帧且按帧号拟合，预测位置相对同步组的中位位移为 <b>{fmt(r.D_median)} mm</b>。其中法向绝对位移中位数为 {fmt(r.Dn_median)} mm。直接给出真实时刻，相同错位图像的误差改善中位数为 {fmt(r.delta_timed_median)} mm。'),
        para('在固定毫秒数的检查中，三档帧率下的位置位移相近。该结果描述选定场景的时差传播，不宜换算成其他球场、机位或球速的通用同步阈值。'),
        head('仍需独立证据的问题'),
        table(['范围','当前边界'],[
            ['真实接触印记','球体压缩、接触时长和滑移均为受控代理。必须独立测量实际球印与参考误差。'],
            ['真实传感器','公开可靠性为模拟特征。尚未验证真实拖影、标定协方差、同步器、遮挡或检测器。'],
            ['置信区间','按独立会话重抽，描述统计量的抽样不确定性。未生成逐球误差椭圆、共形覆盖率或复核阈值。'],
            ['方法比较','本阶段只评估固定 L0。未实现 B1、B2、B3 或联合优化，未训练任何残差网络。']],'words tall'),
        head('规范与技术依据'),
        para(f'场地、触线算界内及球体规格依据 {rules}。Gold 级评估的测量端点见 {itf}。本研究无认证或实测合格结论。'),
        para(f'{cross} 支持区分首次接触和接触后缘。{drag} 用于选择阻力参考量级。单一系数无法覆盖全部速度、球况和空气状态。'),
        para(f'{cv} 与 {ue} 用于定义投影、畸变顺序、坐标和姿态变换。实现细节见工程中的 <code>docs/interface.md</code> 和 <code>protocols/p1_frozen.md</code>。'),
        note('本轮停在 Phase 1。后续方法应在新的独立面板上评估。已公开的本批仿真只保留作回归检验。'))

    index = []
    body = []
    total = len(pages)
    for i,(ch,title,parts) in enumerate(pages,1):
        index.append(f'<a href="#page-{i}"><i>{i:02d}</i> {title}</a>')
        body.append(f'<section id="page-{i}"><header><b>TENNIS LAB　 /　 PHASE 1</b><span>{ch}</span></header>'+
           f'<article><h1>{title}</h1>{parts}</article><footer><span>{right}　 ·　 {day}</span>'+
           f'<strong>{i:02d}　/　{total:02d}</strong></footer></section>')
    css = Path(__file__).with_name('report.css').read_text(encoding='utf8')
    page = ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'+
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>多目网球近线落点重建 · Phase 1 实验报告</title>'+
        '<style>'+css+'</style></head><body><nav><small>PHASE 1　/　研究报告</small><h3>多目网球近线落点重建</h3>'+
        ''.join(index)+'</nav><main>'+''.join(body)+'</main></body></html>')
    import re
    page = re.sub(r'(\d) (?=(?:mm|ms|fps|px|kg/m³|m/s|m|g)\b)',r'\1'+chr(160),page)
    (out/'Phase1.html').write_text(page,encoding='utf8')
    facts = dict(run_id=root.name,ref_events_sha=digest(root/'private/events.parquet'),
                 center_minus_edge_mm=dict(min=gap.min(),median=gap.median(),max=gap.max()),
                 supplemental_120fps_under5_1px=dict(wrong={k:len(v) for k,v in misses.items()},
                    common_wrong_sync_moved_index=common,changed_calls_sync_moved_index=changed),
                 mean_measurements_per_job=float(runtime.measurements.mean()),
                 example_statuses={k:int(v) for k,v in statuses.items()},
                 batch_ms=dict(core_p50=q50,core_p95=q95,read_fit_write_p50=io50,read_fit_write_p95=io95),
                 pages=[t for _,t,_ in pages])
    dump(out/'facts.json',facts)
    return total
