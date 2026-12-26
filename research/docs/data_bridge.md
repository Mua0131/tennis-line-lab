# 把真实相机或 UE 检测接入候选窗

已经实现从公开的 JSON / Parquet 合同到优化器输入的转换。当前精度结论只适用于合成数据。真实相机与 UE 渲染仍待独立验证。

## 一条候选轨迹的文件

先按 interface.md 生成 public 目录。每组数据由 session.json、calibration.json、frames.parquet、observations.parquet 组成。也可使用同名 JSONL 表。新建数据时使用 src/adapters/real.py 中的 frame、detection 和 ingest。会话来源填 real 或 ue。经过验证的独立标定结果才可以进入 calibration.json。

把不同机位上的同一颗球关联起来，再选择一个含一次主要触地的候选窗。统一关联目标编号，使用同一个检测器版本。每台相机截取连续 25 个帧号，码流掉帧也要留帧时隙，写 dropped 并留空检测。相机包内的 t = 0 设为候选中心，时间以秒计。当前联合求解器按 2 至 4 台相机、120 fps、全局快门、窗内各机各自曝光固定进行验证。

在工程根目录执行

    python -m src.bridge import_data/clip01/public packed/clip01.npz --uid 1001 --clock raw
    python -m src.bridge import_data/clip02/public packed/clip02.npz --uid 1002 --clock corrected --jsonl

- raw 用于未写入测时修正的曝光中点。clock_prior_mean_s 填独立热身信号的均值，参考机取零。正值表示真实曝光晚于标签。
- corrected 用于校正量已写进时间戳的录制系统。所有相机额外均值必须为零，否则拒收。适配器只向当前求解器传递校时均值，完整脉冲记录需另存。
- 每个有效检测必须提供实测的 blur_dx、blur_dy、blur_px、visibility_proxy、confidence。方向为图像平面的单位向量。即使拖影长度为零也需给定一致的方向约定。没有检测时保留原因，禁止用真值补齐像素或置信度。
- 适配器会拒绝混合目标、重复时钟修正、未声明参考机、滚动快门、可变曝光、帧号缺口、显著的时间戳间隔异常及可靠性字段遗漏。间隔超过半个标称帧周期的偏离只是导入防错条件，缓慢漂移和隐藏固定时差仍需用独立设备检查。使用其他帧率需先调整帧窗、曝光和校时模型，再做对应的验证。
- 映射后可由 src.acquisition.public.Public.read 读出压缩窗口。使用 src.joint.engine.estimate 进行给定候选窗的研究性重建。真实相机协方差、行时延和热身信息在原始记录中保存，现有仿真先验不会根据硬件自动变成真实传感器先验。

## 保持隔离

uid 是本地无重复数字编号，保留对照表以追溯真实场次。正式研究分区由上游会话清单决定。UE 的 renderer_only 文件中包含真实曝光、轨迹、接触与参考质心，不能放入公开数据。独立标定、公开时标和检测器输出通过转换器，印记与精密时间参考由评分流程单独读取。

正式使用前先人工复查几条已知事件，检查相机顺序、坐标原点、速度方向、首触时间及异常帧流转。迁移后必须在新场景重新估计检测偏差、标定和同步噪声，再用独立校准场次确定共形阈值。未取得这些证据前，不将模拟阈值用于实际比赛。
