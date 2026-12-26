# 多目网球近线落点重建

两台相机拍同一个网球，如果我们只把相同帧号配在一起，会把落点算到哪里？球到底有没有压线？如果系统自己也拿不准，这次判罚要不要交给人看？

本目录从这三个问题出发，提供合成实验的代码、统计表和报告。相机看到的是球心，判罚依据是球印最靠场内的一侧。两者之间的关系还需要近景实拍验证。

**先看结果**　[12 页总述](results/overview/EXPERIMENTS_REPORT.pdf) · [78 页合订本](EXPERIMENTS_REPORT.pdf) · [Markdown 报告](EXPERIMENTS_REPORT.md) · [研究进度](RESEARCH_PROGRESS.md)

## 读哪一部分

| 关心的问题 | 报告 | 可以核对的数据 |
|---|---|---|
| 相机晚拍一帧，估计会移动多远？ | 合订本第 13 至 25 页 | [60、120、240 fps 配对表](evidence/p1/midterm.csv) |
| 反弹前后的帧要怎样一起用？ | [落点重建，13 页](results/phase2/report/Phase2.pdf) | [配对差](results/phase2/tables/paired.csv) · [误差与分位数](results/phase2/tables/summary.csv) |
| 哪些球交给人看？ | [误差区间与复核，12 页](results/phase3/report/Phase3.pdf) | [区域覆盖](results/phase3/tables/coverage.csv) · [按距离分桶](results/phase3/tables/policy_bins.csv) |
| 错判时相机究竟拍到了什么？ | [开发案例](results/phase3/cases/dev/report/Phase3_Dev.pdf) · [封存案例](results/phase3/cases/sealed/report/Phase3_Sealed.pdf) | [封存排名](results/phase3/cases/sealed/top15.csv) · [逐帧记录](results/phase3/cases/sealed/timeline.csv) |
| 多补容易失败的球能提高精度吗？ | [样本生成，12 页](results/phase4/report/Phase4.pdf) | [等预算对照](results/phase4/tables/pairs.csv) · [标注量曲线](results/phase4/tables/budget_curve.csv) |

![四种判罚策略在同分布和时钟跳变下的自动率与错误率](results/phase3/report/figures/05_risk.png)

图中横轴是自动判的球占全部球的比例，纵轴只计算自动判罚中有多少判错。左右两图的量程不同。在同分布的 12,000 个模拟会话中，95% 边缘区间自动判出 8,823 个，错了 27 个。时标在触地附近突然跳一帧时，同一规则会漏掉大量错判。给系统加复核选项，仍然需要单独检查时钟。

## 先核对已有材料

进入本目录。只用 Python 标准库就可以校验公开文件和已登记的代码摘要，并从 CSV 读出四组主要结果。

~~~powershell
python -B audit_tools/check_package.py
~~~

公开版提供汇总数据、按种子的结果、失败案例时间线、图表、booktabs 源码、模型参数、人工复核示例和 64 个渲染任务。逐帧原始数组约 20 GB，按下节重建。为了让所有机器都能核对同一个校验值，请保留 .gitattributes，下载 ZIP 时先完整解压再运行。

## 一键重现实验

验证平台为 Windows 11、CPython 3.13.5、Numba 0.61、Node.js、Playwright 1.62.1 和本机 Chrome。依赖版本见 [Python 锁定文件](requirements-research.txt) 与 [打印依赖](scripts/package.json)。完整流程会生成 PDF，需要已安装 Chrome 或 Edge，并能显示中文。自定义浏览器可执行文件路径由 CHROME_PATH 指定。建议至少留出 35 GB 空间，保留多次运行时另计。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
npm --prefix scripts install --no-package-lock
.\.venv\Scripts\python.exe -B scripts/run_all_experiments.py --run-id study01 --threads 12
~~~

- 默认先重跑阶段 1 的数值准入、生成、推断、统计、出版和复核，然后按顺序执行阶段 2 至 4。新运行不会把随附结果当作训练标签。已有 runs 目录时，换一个新的运行名。
- 主入口设置 BLAS 单线程和 Numba 并行线程。机器核心数不足时可降低 threads。开发集先测吞吐量，主预算、求解参数和映射写进该次运行的 development/frozen_thresholds.yaml。根目录的 [冻结记录](protocols/frozen_thresholds.yaml) 对应首次正式实验。
- 每次运行都会生成 runs/study01/overview/COMPLETE.pdf、分阶段报告、artifact_index.json 与 verification.json。阶段 1 独立写到 runs/study01_p1。结果目录与随附的 results 分开。
- 仅重跑后续阶段可加 --skip-phase1。停止位置可选 --until phase2 等。已封存完整分块可在同一运行名下用 --resume 继续。若有未封存的中断文件或源代码漂移，保留记录并使用新运行名。
- 原始数组仍在本地时，可使用下面的只读复核命令。它会再次解析数值数组、核对封存顺序、文件依赖、表格分母和印刷输出。只有公开材料时使用上一节的简版检查。

~~~powershell
.\.venv\Scripts\python.exe -B scripts/run_all_experiments.py --run-id study01 --verify-only
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B -m pytest -q scripts/test_audit.py
~~~

另有两个可选工具。两次完整运行均通过验证后，用 audit_tools/compare_replay.py 和两个运行目录比较数字。安装好带离线包缓存的 Tectonic 后，audit_tools/check_tex.py 可逐份编译 9 个表集。复现结果相同只说明计算可重复，同一批随机种子不会增加独立样本量。

## 找到对应代码

| 内容 | 入口 |
|---|---|
| 研究假设、边界、开发集选择规则 | [本地登记](protocols/preanalysis.md) · [统一配置](protocols/design.yaml) · [原始实验矩阵](protocols/p0/matrix.csv) |
| 物理和相机参考实现 | [physics](src/physics/) · [camera](src/camera/) · [阶段 1 配置](configs/phase1.yaml) |
| 独立会话、异步曝光、可见度与标签隔离 | [acquisition](src/acquisition/) · [公开输入接口](src/acquisition/public.py) |
| 三角化、分段拟合、异步适配与联合优化 | [joint](src/joint/) · [方法注册](src/joint/engine.py) · [可靠性映射](src/joint/reliability.py) |
| 协方差、共形校准、自动判罚 | [inference](src/inference/) · [统计量](src/statistics/) |
| 开发、运行、评分、独立核验 | [studies](studies/) · [一键入口](scripts/run_all_experiments.py) · [测试](tests/) |
| 制图和排版 | [分阶段图文](src/paper/) · [合订本](scripts/overview.py) |

阶段 1 归档中的 algorithms 和 uncertainty 两个说明文件保留当时的计划。后续算法实现集中在 joint 与 inference。每章 report/figures 里的同名 PNG 为 300 DPI，PDF 与 SVG 是矢量版。report/tables 提供 Markdown 和 booktabs 两种格式。用 [读表说明](docs/read_results.md) 检查单位、分母和缺失标志。

## 接入 UE 和真实相机

[UE 镜头方案](docs/ue_hard_sample_manifest.md) · [64 个试渲染任务](ue_pilot/) · [实拍检查清单](docs/real_capture_checklist.md) · [拍摄记录空表](docs/real_capture_log.csv) · [数据接口](docs/data_bridge.md)

程序只接收已关联、含候选触地时刻的时间窗。现有数据由物理和传感器模型生成。UE 任务完成了坐标往返检查，尚未渲染真实图像。没有真实比赛准确率、正式设备认证或端到端实时性结论。
