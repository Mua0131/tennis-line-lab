"""Generate practical protocols from the fixed study and measured tables."""
from pathlib import Path
import sys,json,shutil,math
import numpy as np
from studies.ledger import read_rows,write_rows,parse,receipt,digest,put,ROOT
from src.acquisition.panel import CAMERAS,rig
from src.joint.camera import pin


def camera_board():
    cam=rig(CAMERAS[:2])
    target=np.array([-1.,0.,.7])
    # Upright board with normal X. Check both views, corners, perspective and distortion.
    rows=[]
    for step in (25,100,150,180,200,250):
        v=step*.001
        for i,c in enumerate(cam):
            center=target.copy()
            center[2]=max(.70,3.5*v+.15)
            u,y=np.meshgrid((np.arange(11)-5)*v,(np.arange(8)-3.5)*v)
            p=np.stack((np.zeros_like(y),u,y),axis=2)+center
            uv=np.array([[pin(c,*pt)[:2] for pt in line] for line in p])
            hx=np.linalg.norm(np.diff(uv,axis=1),axis=-1)
            hy=np.linalg.norm(np.diff(uv,axis=0),axis=-1)
            rows.append(dict(mm=step,camera='AB'[i],z_m=center[2],active_width_m=step*.010,active_height_m=step*.007,
                horizontal_min=hx.min(),horizontal_max=hx.max(),vertical_min=hy.min(),vertical_max=hy.max(),
                min_pitch_px=min(hx.min(),hy.min()),framed=bool(np.all((uv>=0)&(uv<[1920,1080])))))
    return rows


def write(run):
    p4=run/'phase4'
    doc=run/'docs';doc.mkdir(parents=True,exist_ok=False)
    ue=run/'handoff'
    for name in ['ue_hard_sample_manifest.json','ue_roundtrip.csv']:
        shutil.copyfile(ue/name,doc/name)
    a=parse(doc/'ue_hard_sample_manifest.json')
    v=parse(ue/'ue_verified.json')
    p=np.asarray(a['mixture_2000'])
    prob=np.asarray(a['expected_probabilities'])
    counts=np.round(p*2000).astype(int)
    levels=[
       ['距线不足 5 mm','绝对值在 5 至 150 mm 分四档等概率','0 至 5 mm'],
       ['高速','15 至 30 m/s','30 至 45 m/s'],
       ['长曝光','0.125 至 0.5 ms','1 至 2 ms'],
       ['较大残余时差','0 至 0.16 帧','0.5 至 1 帧'],
       ['遮挡 B 机','无连续缺口','触地前后合计 16 至 64 ms'],
       ['窄机位','间距 12 m','间距 1 m']]
    table='\n'.join(f'| {lab} | {low} | {high} | {100*prob[j]:.2f}% | {int(counts[j])} |'
                    for j,(lab,low,high) in enumerate(levels))
    ue_doc=f"""# UE 底线镜头批量渲染说明

先核对一个静止球和两条运动轨迹，再用 64 个小样覆盖每种条件。之后是否批量渲染，取决于图像是否能通过下面的检查。现有结果均来自数值仿真，尚未在 UE 中验证。定向采样用于暴露薄弱环节，本轮实验没有证明它能提升平均判罚表现。

## 选择文件

- `ue_hard_sample_manifest.json` 保存全部 64 格的参考概率、困难测试概率和三个种子分别挖到的定向概率。场景用固定的六位二进制字符串表示，左起依次对应下表。读 CSV 时按字符串保留前导零。
- `runs/{run.name}/handoff/ue_pilot/` 已有 64 个镜头和 index.csv。每个镜头包含 2 台相机、各 25 帧、相机姿态、触地节点、每帧曝光子采样位置以及触地前后的速度。访问权限为 renderer_only。压缩交付的示例在 ue_pilot 目录。
- Targeted 使用三个开发挖掘分布的算术平均，按最大余数法给每格分配整数镜头。下表给出 2,000 条镜头的边际计数。同一镜头可以命中多行，不能把这些计数相加。不要按六个边际概率独立采样，否则会丢失格子之间的关联。

| 条件位 | 低档 0 | 困难档 1 | 理论占比 | 困难档镜头 |
|:--|:--|:--|--:|--:|
{table}

距离按整个接触期间最靠场内的印记边缘计算。低档四段为 5–20、20–50、50–100、100–150 mm，每段内均匀。距离正负各半。沿线位置在 ±3 m 内，入射俯角 10° 至 25°，方位角 ±20°，首触时刻相对候选中心 ±20 ms。除六位联合分布外，连续量按代码说明在各自档内均匀生成。

## 生成可读入蓝图或 Python 的镜头数据

在研究项目根目录执行下列命令。每次改用新目录和新的 run-id，避免覆盖与父球复用。这里的 run-id 是 0 到 999 的整数。Pilot 用 64 条时每格一条。

    python scripts/export_ue_batch.py --arm Pilot --count 64 --run-id 1 --out render_jobs/pilot_01
    python scripts/export_ue_batch.py --arm Targeted --count 2000 --run-id 2 --out render_jobs/targeted_02
    python scripts/export_ue_batch.py --arm Random --count 2000 --run-id 3 --out render_jobs/random_03
    python scripts/export_ue_batch.py --arm Stratified --count 2000 --run-id 4 --out render_jobs/stratified_04
    python scripts/export_ue_batch.py --arm Hard --count 2000 --run-id 5 --out render_jobs/holdout_05

以上命令只生成镜头 JSON、索引和校验值。UE 内的关卡、材质、渲染队列和实际图像仍需在目标工程中制作。正式训练先保留随机对照，三种训练策略使用相同预算、同一检测器和标注规则。Hard 只用于独立测试，训练与选参都不能读取。真实采集另建会话。

## 在 UE 中搭场景

1. 底线外沿中点为原点。研究坐标 x 朝场外、y 沿线、z 向上。UE 中厘米坐标为 100 × (x, −y, z)。底线从 x = 0 向负向延伸，线宽取实测值，正对外沿旁另设控制点。球半径 3.35 cm。
2. 采用 camera_poses 中的 center_cm 和 actor_quat_xyzw。A 在 (600,600,400) cm，B 在 (600,−600,400) 或 (600,500,400) cm，瞄准 (−100,0,70) cm。以数据文件给出的四元数为准，勿再次翻转 Y。
3. 图像 1920 × 1080，水平和竖直焦距均 1,200 px，主点 (960,540)，左上像素中心为 (0,0)。若模拟针孔水平视野，初值为 2 atan(1920/2400) ≈ {2*math.degrees(math.atan(.8)):.3f}°。关闭自动裁切、镜头呼吸和二次屏幕缩放。用标记点核对半像素偏移。
4. 先关镜头畸变检查理想投影，再按 Brown 系数 (−0.05, 0.01, 0.0002, −0.0001, 0) 畸变一次。逐次核对画面四角、底线端点、球和高度杆，保留原始图与畸变图。
5. 按 samples 的 t_s 驱动球心位置。序列起点加 center_epoch_s，避免负帧。禁用引擎二次碰撞和物理积分。在触地至离地期间 visual_z_scale 仅是形变外观代理，不作球印实测。每个样本都有首触和离地节点，禁止跨过节点作平滑插值。

## 曝光、时间标签和遮挡

- 按 frames 内 physical_mid_s 在真实曝光时刻渲染。每帧的 render_subsamples_s_weight 给出时间和权重，跨过触地或离地时已分段。在每个子时刻取相同 t_s 的球心，按权重在线性光空间合成，关闭引擎附加运动模糊。若使用原生快门积分，删除外部积分，记录方案并对比静态边缘扩散。
- 标称 120 fps。B 机曝光相位在半帧内随机，时差独立加在时间标签上，逐帧抖动标准差 0.05 ms。观测端只接收 nominal_pts_ns、曝光长度、独立热身校正与检测器实测输出。时差正值表示实际曝光晚于热身校正后的标签。不能把同一偏差同时加进球轨迹和时标。
- apply_B_gap 为真时只遮挡 B 视角，遮挡窗口放在首触前后。先用帧掩码复验，再用遮挡物实渲并记录可见比例。图像已有拖影，不再人工给检测器输出叠加同一份像素噪声。采样偏差和标定扰动另存私有日志。
- 公开输入走 src/adapters/real.py 的 frame、detection、ingest，source 选 ue。由独立标定记录生成公开外参，勿从渲染清单回填。实例标签、真实时差、球心、真实像素、遮挡真值与印记只进评分目录。模型适配说明见 data_bridge.md。

## 交接验收

Python 侧已用 {v['cases']} 条镜头、{v['frames']} 帧核对 UE 相机姿态与针孔投影，最大差 {v['pinhole_max_px']:.3g} px。重新接入畸变和曝光后，与合成质心最大差 {v['max_px']:.3g} px。这里只验证数值合同。任何一项 UE 目标机检查尚未通过时，暂停大批量渲染。

- [ ] 保存静止球、九个平面控制点与两根高度杆的预期像素和实渲像素，检查旋转、镜像、深度、遮挡和视场。
- [ ] 重放一帧跨首触、一帧跨离地和一帧长拖影，检查质心、拖影长度及时间方向。
- [ ] 同一轨迹导出理想标签和有时差标签两份，核对更改时标不会改变渲染像素。
- [ ] 检查 64 格每格有一条可读样例，再开始下一批。公开观测更换或清空真值文件后，估计结果必须逐位一致。

坐标与单位参考 [Epic 坐标定义](https://dev.epicgames.com/documentation/en-us/unreal-engine/coordinate-system-and-spaces-in-unreal-engine)。前期合同另见 interface.md。
"""
    (doc/'ue_hard_sample_manifest.md').write_text(ue_doc,encoding='utf8')

    geo=parse(ROOT/'evidence/p0/12_board_geometry.json')
    p1=read_rows(ROOT/'evidence/p1/midterm.csv')
    one=next(z for z in p1 if int(z['fps'])==120 and float(z['frames_B'])==1.)
    p2=read_rows(run/'phase2/tables/summary.csv')
    def val2(condition):
        return float(next(z['edge_p95'] for z in p2 if z['condition']==condition and z['method']=='Ours'))
    q3=read_rows(run/'phase3/tables/coverage.csv')
    jump=next(z for z in q3 if z['domain']=='S2_jump' and z['method']=='EdgeCP' and z['nominal']=='95')
    failure=read_rows(p4/'posthoc/groups.csv')
    high=next(z for z in failure if z['domain']=='Hard' and z['narrow']=='1' and z['offset']=='1')
    pitch=camera_board()
    write_rows(doc/'board_projection.csv',pitch)
    rows=[]
    for size in [25,100,150,180,200,250]:
        q=[z for z in pitch if z['mm']==size]
        rows.append(f"| {size} | {q[0]['active_width_m']:.2f} × {q[0]['active_height_m']:.2f} | {1200*size/1000/geo['aim_distance_m']:.2f} | {min(r['min_pitch_px'] for r in q):.2f} |")
    table='\n'.join(rows)
    real=f"""# 底线双机位试拍清单

建议首轮先解决两个问题。两台相机能否在同一时间看到球？划线附近的实际接触印记能否由另一套设备独立量出？先带回能回答这两点的原始文件，再扩大样本数量。

下列尺寸、拍摄数量和相机设置均为试拍建议。表中格距来自几何计算，实验误差来自仿真。尚无场地标定、实测同步精度或真实判罚准确率的验收数据。

## 1　器材与场地

- [ ] 确认拍摄许可，记录场地材质、线宽、干湿、光照、用球批次和球压状态。画出跑动区与设备区，避免设备、线缆、标记点影响击球路线。机位放在场外经场馆允许的固定位置。
- [ ] 主机 A、B 使用固定镜头、相同采集模式，优先全局快门和公共触发。备公共脉冲源、可记录的高亮时标灯、采集日志、三脚架、卷尺、水平仪、刚性标定板、刻度尺和独立近景相机。镜头焦距、对焦、分辨率、曝光、裁剪或防抖一旦改变，记录新配置并重新验证。
- [ ] 原点设在底线外沿中点。x 轴垂直底线指向场外，y 轴沿底线，z 轴向上。标出 x = −1、0、+1 m 与 y = −3、0、+3 m 交点，沿球路另放高度已知的标志杆，拍完撤下。留出一部分点只作误差检查。

## 2　把原棋盘换成看得清的板

原板有 9 × 6 个内角点，实际为 10 × 7 个黑白格。焦距 1,200 px，目标点距离约 {geo['aim_distance_m']:.2f} m。正对光轴时，单格的像素宽度约为焦距乘实际格长，再除以距离。25 mm 只占 {geo['frontoparallel_pitch_px']:.2f} px。板面竖直放在两机中间时有透视缩短，最远角可能更小。

| 单格边长（mm） | 图案净尺寸（m） | 正对估算（px） | 双机竖板最小格距（px） |
|--:|--:|--:|--:|
{table}

计算方法见 board_projection.csv。两机按下节位置，板面 x = −1 m，内外格线交点都纳入，镜头畸变同仿真。板心高度至少 0.70 m，较大的板下缘距地 0.15 m。最小值取全部水平和竖直相邻点的较小距离。该值没有考虑打印误差、失焦和运动。

- [ ] 首选 200 mm 方格，图案 2.00 × 1.40 m，四边另留 0.10 m 白边，成品约 2.20 × 1.60 m。先拼出一段试拍并看两机远角原图。运输受限可用 150 mm 方格，图案 1.50 × 1.05 m。若角点时有时无，先增大投影尺寸或改变位置。
- [ ] 采用哑光硬底，拼缝避开角点。打印关闭适应纸张，分别实量横竖连续五格、对角线和板面翘曲。把实测格长填入标定程序，拍照留证。原 A4 模板可保留给近景使用。
- [ ] 每台相机先拍 20 至 30 组分散的姿态，覆盖中央、边角、不同距离和俯仰角。另留至少 5 组完全不同姿态，不能把同一姿态的相邻帧分别放进拟合和验证。共同可见的姿态单独留档。
- [ ] 分别记录角点检出率、留出姿态重投影 RMS 和 P95（px）、留出控制点三维误差和沿底线法向误差（mm）。查看残差矢量是否沿边缘呈系统方向，保存 K、畸变、R、C、协方差与有效时间。任何一台松动后重测。

## 3　机位与高速曝光

- [ ] 参考模拟布置为 A (6,−6,4) m、B (6,6,4) m，均朝 (−1,0,0.7) m。高度和间距是复现实验几何的参考。若现场不允许，使用实测机位，重新核对交会角、球的像素直径和视场，不把仿真坐标填作实测值。
- [ ] 先拍静态九点、滚动球和抛落球，逐帧核对底线外沿、球心与首触前后各约 100 ms 的共同可见区。检查持拍者、球网、反光和背景的影响。出框和漏检按原始帧号保留。
- [ ] 主相机可先试 120 或 240 fps。仿真窗口适配器目前按 120 fps、25 个时隙验证。240 fps 保存原帧与时间基，另建对应窗口和校时模型，勿改写帧率冒充 120 fps。先试 0.125、0.25、0.5 ms 快门，在光照允许范围内比较拖影和检测置信度。
- [ ] 困难面板中，1 m 窄间距同时遇上较大时差时，{high['n']} 个球里有 {high['invalid']} 个求解失败。先扩大共同视角，再测试困难几何。遇到求解失败要保留原始候选窗、帧号和停止码。

## 4　同步验证要看到同一次曝光

- [ ] 公共触发同时记录两机的帧计数器和原始 PTS，保存时基分子分母、曝光起点或中点的语义、硬件校正量、实际曝光长度、增益和读出方式。先减整型时间原点，再换算秒。已校正过的时标不能重复加偏差。
- [ ] 让同一发光时标同时出现在两幅图中，开拍前后各录一次，连续拍摄中穿插重复验证。若沿用仿真热身设计，用 24 次独立定时事件拟合相对偏移，再用留出的另一组检查。仅在两幅图里找到亮起的帧，不能证明已达到亚毫秒同步。需要触发记录、经过验证的编码光源或独立测时设备支持。
- [ ] 分开报告平均有符号偏差、绝对偏差 P95、抖动、随时间的漂移和计数器跳变。用相邻两次校时之间的偏移变化除以经过时间，再乘一百万得到 ppm。若使用滚动快门，还要验证行时延和扫描方向。
- [ ] 120 fps 下 1 帧为 8.33 ms。第一阶段的同批 {int(one['n']):,} 个模拟球中，按帧号匹配、B 机晚一帧时，两次落点估计的水平间距中位数为 {float(one['D_median']):.2f} mm。另按每个球分别计算错帧和同步时对真值的水平误差，前者减后者的中位数为 {float(one['delta_median']):.2f} mm。第二阶段的联合重建测量的是相对真值的印记误差，固定晚一帧的 P95 为 {val2('F3_residual_1'):.2f} mm，窗内突然跳一帧为 {val2('F3_jump_1'):.2f} mm。
- [ ] 如发现跳变、倒序、重复计数、时标含义不清或明显漂移，标记该窗人工复核并重新同步。第三阶段正负一帧跳变下，95% 印记区间只覆盖 {100*float(jump['coverage']):.2f}% 的测试球。不能只看算法给出的置信区间。
- [ ] 用现场测得的球速和目标误差倒推同步预算。例如法向速度 25 m/s 时，0.2 ms 对应 5 mm 运动距离。它是排查时钟的量级参考，不能当作三维落点误差或验收结论。

## 5　给球印安排独立参考

- [ ] 近景相机对准底线局部，尽量垂直地面。先在同一平面拍有刻度的尺和控制点。若横向覆盖 0.60 m、有效宽度 1,920 px，理想采样约为 0.313 mm/px，仍需实测局部畸变与读数误差。
- [ ] 另设贴近地面的侧视机位观察压缩和离地，优先试 1,000 fps 或更高帧率并使用短曝光。4 ms 接触在 1,000 fps 下仅跨约 4 个帧周期，在 240 fps 下约一帧。先验证可见性与同一时基，不能从空中球心轮廓猜出被球遮挡的接触印记。
- [ ] 若球底不可见，使用场地允许且事先验明不会显著改变反弹的独立留痕或接触测量方法。保存印记、线和刻度同框的正视图。同步测量反弹差异。没有可靠印记时只提交球心与时刻研究，印记标签写“不可用”，禁止以求解器自己的椭圆代填。
- [ ] 两人独立描出底线外缘和印记最靠场内边缘，记录有向距离、参考误差和分歧。若参考区间跨零，标为不确定。区分首次接触、离地、球心投影和接触期扫过的区域。另存几次重复测量，用来估计标注噪声。

## 6　先带回一批能复查的数据

- [ ] 首轮按原计划试拍 60 球，约每 5 cm 一档，另补底线内外各 0–5、5–20、20–50 mm 的目标球。用实际印记距离重新分桶，不能用计划瞄准点作真值。样本不足的桶如实留空。
- [ ] 按场次、标定批次和回合保存文件，原片只读，做校验和。记录相机序列号、快门、触发模式、时间基、丢帧、光照与遮挡。把开发、拟合、共形校准、盲测分成独立场次，同一父球全部帧和视角始终跟随同一分组。
- [ ] 带回原始视频、帧时间表、标定照片与实际尺寸、控制点真值、独立同步记录、近景参考、观测日志、复核清单。填写 real_capture_log.csv 表头各列。正式实测前重新估计传感器噪声和时钟先验，在独立真实校准集上重新求区间。保留失败样本。
"""
    (doc/'real_capture_checklist.md').write_text(real,encoding='utf8')
    names=['session_id','calibration_batch','rally_id','trajectory_id','split','rig','camera_ids','lens_focus',
           'frame_rate','exposure_us','global_or_rolling','pts_timebase','time_semantics','sync_origin','applied_clock_correction_us',
           'residual_bias_us','abs_offset_p95_us','jitter_us','drift_ppm','jump_count','missed_frames',
           'grid_mm','check_rms_px','holdout_normal_mm','reference_method','signed_edge_mm','reference_uncertainty_mm',
           'contact_duration_ms','reference_quality','review_reason','video_uri','calibration_uri','clock_uri','reference_uri','sha256']
    (doc/'real_capture_log.csv').write_text(','.join(names)+'\n',encoding='utf-8-sig')
    for k in ['data_bridge.md','interface.md']:
        shutil.copyfile(ROOT/'docs'/k,doc/k)
    receipt(doc,'handoff.json',dict(run=run.name,p1=digest(ROOT/'evidence/p1/midterm.csv'),
            calibrated=False,ue_rendered=False,operational=False,board_points=len(pitch)))
    print('Hand-off materials written to',doc)


if __name__=='__main__':write(Path(sys.argv[1]))
