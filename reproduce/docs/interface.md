# 相机、UE 和真实测量交接

## 使用路径

在工程根目录通过 PowerShell 7 执行 `./run.ps1 -Action sample -RunId fourcam01`，会在 `runs/fourcam01/` 生成四相机样例。重跑选新名称。交付的正式运行中，可直接打开 `gate/example/`。该样例来自独立自检轨迹，包含二次阻力、有限接触、四台相机、镜头畸变、标定微扰、不同步、曝光、拖影、单机遮挡、检测漏失和一条掉帧记录。它与中期对照使用的纯重力、双机、瞬时曝光条件分开。

### 公开观测

仅将 `public/` 给推断端。优先使用 `PublicBundle.read(path)`，可选 `use_jsonl=True`。JSON Schema 位于 `schemas/`，对应 `src/contracts/spec.py`。逐帧和逐检测的 schema 是一行记录的定义，Arrow 类型由 `src/contracts/io.py` 给出，版本为 tennis.phase1.v1。两种读法均执行外键与数值检查。

| 文件 | 约定 |
|---|---|
| session.json | 场次、时钟原点、场地系、单位、参考机和底线。W 原点为目标底线外沿中点，x 指向场外，z 向上，右手系 |
| calibration.json | 估计 K、R_cw、C_m、五参数畸变、图像尺寸、标定有效期及剩余时差先验。矩阵作用于列向量，Xc=R_cw(X−C)。左乘旋转微扰的 15 维协方差顺序写入记录 |
| frames.parquet / .jsonl | 联合键 session_id、camera_id、frame_id。保存原始 PTS 和 epoch、整数有理数时基、帧时间语义、曝光、行延迟、URI 和状态。JSON 中 int64 用十进制字符串。先减整型 epoch 再换算秒 |
| observations.parquet / .jsonl | 帧外键、回合、轨迹、候选球和检测器 ID。名义曝光中点以秒计。像素中心从 (0,0) 起，x 向右，y 向下。无检测可缺行或使用 valid=false、原因码和空坐标。掉帧整帧无检测 |

公开可靠性包括带噪声的拖影方向和有效长度、可见性代理、置信度、像素协方差上三角、可空的热力图二阶矩和峰度。代理协方差是启发式估计，未校准。合成器无真实热力图，保留空值。真实图像候选由调用者提供。重投影残差由预测后计算。禁止复制真实可见比例、注入偏差、真时差或接触标签到公开层。

### 受限数据

- `private/trajectory.parquet` 提供事件处显式节点、位置、速度、角速度、四元数、接触分支及椭圆中心与行优先 2×2 矩阵 L。位置用带速度的 Hermite 插值，姿态用四元数 SLERP，禁止跨越事件平滑。接触状态变化中姿态用分段中点角速度近似积分。
- `private/truth_events.parquet` 保存首触和离地时间、球心、两侧速度、自旋、边缘距离、对应时刻和标签。真实相机、时钟、传感器注入量、求解容差、球场和球参数保存在同层 `truth.json`。两者联合使用。
- `references` 为外部标注预留表。参考影像、标尺、时间和边缘上下界、标注人员、歧义原因要单独保存。真实标签区间跨零应标记歧义。样例没有实拍证据，不生成假实测标签。
- 目录隔离属于工程数据流约定。部署应再按用户或进程配置只读目录和访问控制。

## 接入 UE

1. 在受限渲染环境读取 `renderer_only/ue.json`。世界位置、速度分别为 100 S p 和 100 S v，其中 S=diag(1,−1,1)，单位 cm 和 cm/s。角速度为 −Sω，单位 rad/s。若 UE 接口要求度，再换算。相机局部向量从 (x,y,z) 映射到 (z,x,−y)。相机 Actor 的四元数表示局部到世界，顺序 xyzw。
2. 采用清单内的姿态、真实内参、时刻和子帧权重。主点偏离图像中心时启用离轴投影。禁用引擎二次弹跳。球心高度已含压缩，接触贴片另给轮廓。真实网格形变、着色及遮挡物几何需在 UE 端按场景实现。
3. 畸变与曝光平均各启用一次。自建子帧叠加时关闭引擎重复运动模糊。时间窗遮挡可由传输权重近似，已有实际遮挡物时不要重复施加。全局快门是主场景。滚动快门仅给投影中心所在行的时间近似。
4. 用真实控制点检查尺寸、轴向、像素中心与边线外沿。导出图像与名义时刻，检测器返回 `real.ingest(...,source='ue')`。不回传实例标签、真投影或真实曝光时刻。当前仅完成数值投影往返，尚未运行 UE。

## 接入真实相机

通过 `src.adapters.real.frame`、`detection` 和 `ingest` 组合记录。相机标定从 `Camera` 与 `calibration_record` 构建，使用真实的世界外参、畸变顺序、裁切和时基。不能把双目标定的相对平移 mm 当成世界光心 m。硬件同步修正只能应用一次。留出棋盘姿态和场地控制点验证，并保存独立同步事件。底线近景真实参考与训练、校准、测试分开。测试中的真实格式样例只验证整数时间、候选与分区约束。

## 批量对照的紧凑格式

为了避免重复存储同一个触发窗口，P1-S/T/X 的固定针孔观测另用矩阵形式。每个 `input/pixels/*.parquet` 按 parent_id 对应 2×F×2 的 float64 张量，C 顺序为相机、从早到晚帧、u/v。视场损失用 NaN 掩码，只在紧凑矩阵内使用。公开交换层统一用 null。对应的 `input/requests.json` 提供每个任务传入的 2×F 时刻表。匿名任务与实验组如何关联只在评分端的 `private/links.json`。盲读进程只读 `input/`，未调用完整传感器噪声链。正式对照的每条轨迹可由 `private/split.json`、`private/events.parquet` 与 `private/model.json` 重建。

技术依据见 [OpenCV 相机模型](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)、[Epic 坐标系](https://dev.epicgames.com/documentation/en-us/unreal-engine/coordinate-system-and-spaces-in-unreal-engine) 与[长度单位](https://dev.epicgames.com/documentation/en-us/unreal-engine/units-of-measurement-in-unreal-engine)。
