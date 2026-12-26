# 多目网球近线落点重建 · Phase 1

本阶段实现可控仿真、独立数值验收、数据接口和双机时差实验。没有实现 Phase 2 的 B1、B2、B3 和联合估计器，也没有学习模块、共形预测或复核阈值。

## 从哪里开始

正式记录编号为 `p1_20261226_01`。本机工程的报告位于 `runs/p1_20261226_01/report/`。精简复现包将少量参考文件放在 `reference/`，同一份主报告和表格可直接阅读。

| 资料 | 位置或用途 |
|---|---|
| 中期检查表 | `report/Midterm.pdf` 为可单独使用的一页摘要 |
| 完整实验 | `report/Phase1.pdf` 或 `report/Phase1.html`，网页内嵌六幅图，可离线浏览 |
| 表格 | `report/tables/paper_tables.md` 和 `.tex` 是十张主表，`all_conditions` 为完整表集。使用 booktabs 宏包。插入单张时复制相应 table 环境 |
| 原始聚合 | `tables/midterm.csv` 为 1 px 下 12 个主条件。`main_all.csv` 为两档噪声和三个方法。`pooled.csv` 汇总全部条件 |
| 统计复核 | `tables/per_seed.csv`、`decisions.csv`、`failure_counts.csv`、`bootstrap.json`。指标含义见[计算说明](docs/methods.md) |
| 数值验收 | `gate/sanity.json`、`ideal.csv`、`sensor.csv`、`drag.csv`、`jacobians.json` 及 `log/tests.xml` |
| 四机样例 | `gate/example/` 及[接口文档](docs/interface.md)，包括 UE 只读渲染清单和 JSON / Parquet 观测。未调用 UE 或实拍设备 |
| 数据和预案 | [冻结协议](protocols/p1_frozen.md)、[YAML](configs/phase1.yaml)、[结构约束](schemas/) |
| 独立验证 | `verified_numerical.json`、`verified.json`。记录直接抽样、独立最小二乘和全量重评分结果 |

正式运行约占 1.1 GiB，主要为逐帧像素、逐观测残差、逐球预测和评分。复跑建议预留至少 2 GiB。原始 A1 材料、旧数据和设备实拍均非运行依赖。

## 一条命令重现

已验证的数值环境为 Windows 11、PowerShell 7、CPython 3.13.5。工程附 [requirements.lock](requirements.lock)。本机已有相应 Python 依赖时，在工程根目录执行。

```powershell
pwsh -NoProfile -File .\run.ps1 -Action all -RunId repeat01
```

每次使用**新名称**。运行入口将临时文件、缓存、样本、日志和结果放在当前工程所在盘。先锁定核心文件和参数，再执行单元测试、数值门槛、数据生成、盲读预测、评分、配对重采样、图表和独立复核。任何不合格检查都会中止，失败目录会保留。已有运行目录不会被新实验覆盖。

如需逐阶段运行，用同一个新名称按顺序执行。

```powershell
.\run.ps1 -Action gate   -RunId repeat02
.\run.ps1 -Action study  -RunId repeat02
.\run.ps1 -Action report -RunId repeat02
.\run.ps1 -Action verify -RunId repeat02
```

仅需四机接口样例时用 `.\run.ps1 -Action sample -RunId fourcam01`。这条命令只读取自检角色的一条轨迹。

若从精简包重现，可与随包参考摘要逐文件比较。只对同一数值环境承诺本次比对的结果。跨平台时请另查浮点、字体和压缩库的差异，保留所有差异记录。

```powershell
python -B .\scripts\compare.py .\reference .\runs\repeat01
```

### 新机器依赖

以下为可选的独立环境安装。需可访问相应的依赖源，启动脚本不会自动安装软件。使用已有数值环境可以跳过这些步骤。

```powershell
$env:TEMP = $env:TMP = (New-Item -ItemType Directory -Force -Path .\.work\temp).FullName
$env:PIP_CACHE_DIR = Join-Path $PWD '.work\pip'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\run.ps1 -Action all -RunId repeat03 -Python .\.venv\Scripts\python.exe
```

离线 HTML、300 DPI PNG、矢量 PDF 插图、SVG、Markdown、LaTeX 和统计表均由 Python 生成。完整报告的自动 PDF 排版额外使用本机 Chrome 或 Edge、Node.js、Playwright 和中文字体。需要新装排版依赖时，在生成报告**之前**执行 `npm install --ignore-scripts --prefix scripts --cache .work/npm`，使用本机浏览器即可。找不到 Chrome 时可设置 `CHROME_PATH`。没有排版依赖时保留离线网页和所有图表，并明确记录跳过 PDF 排版。交付包已含本次成品。

## 可追溯性

- 参数和数值代码以 `source.sha256.json` 和 `snapshot/` 固定。正式测试只使用在新面板中事先分配的会话。每个会话只贡献一个目标事件，所有条件和噪声变体按 parent_id 配对。
- 观测、真值、预测、评分和统计表各有独立 SHA-256 清单。预测清单完成后才进入评分。推断进程只读取 `input/`，明确已知时刻组例外是传入的时刻值。表格与代码按绝对 SI 单位计算，展示换算为 mm 和 ms。
- `scripts/verify.py` 使用另一种最小二乘与求根、直接重采样和从坐标重算的统计对照。`scripts/pdf_audit.py` 可由装有 pypdf 的解释器检查分页、链接和矢量插图。
- 复跑只为核对确定性。增加样本量、改动参数或选择估计器时必须使用新的独立评估面板。旧的公开测试球只能作回归。新协议应同时更新配置和放行条件。

## 研究边界

主实验固定原 L0 的触地前重力外推。完整传感器引擎用于自检和接口示例。主实验限定瞬时、精确标定和完整观测，以单独观察时序效应。真实设备时钟、检测器、球印和场地还没有实测验证。报告中的配对区间反映抽样波动，不代表单球落点置信区间。
