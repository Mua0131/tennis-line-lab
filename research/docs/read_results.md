# 读表与复核

如果老师问“误差到底有多大”，先确认在比较哪两个点，再确认是哪批球以及分母中有没有无解球。下面每个例子都可以直接在公开表格中找到。

## 1　相差一帧时的四个数

打开 [阶段 1 的配对表](../evidence/p1/midterm.csv)，筛选 fps 为 120 且 frames_B 为 1 的一行。名义帧号配对，1 像素定位噪声，两台相机的真实曝光时刻相差约 8.33 ms。

| 表头 | 对每个球先算什么 | 6,000 个球的中位数 |
|---|---|---:|
| D_median | 错帧估计与同步估计之间的平面距离 | 64.97 mm |
| Dn_median | 两次估计在垂直底线方向相隔多远 | 40.94 mm |
| xy_median | 错帧估计与首次触地球心投影真值的距离 | 65.91 mm |
| delta_median | 错帧时对真值的误差减去同步时对真值的误差 | 48.84 mm |

最后一行按球先做差再取中位数。把两列中位数直接相减会得到另一个量。要复核使用真实曝光时刻的 14.01 mm，请在 [完整主表](../evidence/p1/main_all.csv) 找 main_120_1_3_known 行的 xy_median。这是知道模拟曝光时刻时的对照。

## 2　估计球心和判压线

坐标原点在底线外缘中点。x 指向场外，y 沿底线，z 竖直向上。位置误差以首触球心在地面的投影为参照。判罚取接触过程中球印最靠场内的点。设其有符号法向距离为 d，d ≤ 0 为界内，d > 0 为界外。半径、压缩和滑移进入接触模型。真实球印需独立测量。

在 [阶段 2 总表](../results/phase2/tables/summary.csv) 将 condition 设为 C_window_warm。保留 B3matched 与 Ours 两行，同球、相同热身时钟信息、同等剩余校时自由度。读完绝对误差后，再在 [配对表](../results/phase2/tables/paired.csv) 选择 reference 为 B3matched，treatment 为 Ours。

| 字段 | 单位与含义 |
|---|---|
| xy_* | 水平二维欧氏距离，mm |
| normal_* | 垂直底线的球心位置误差绝对值，mm |
| edge_* | 公共球印解码后边缘距离的绝对误差，mm |
| time_* | 首触时刻误差绝对值，ms |
| n、valid、invalid | 总球数、有效估计数、无解数 |
| mean、median、rmse、p95、max | 平均、中位、均方根、第 95 百分位、最大值 |
| _lo、_hi | 对应估计量的区间下界、上界。配对差使用种子内会话重抽 |
| edge_p95_diff | 两方法在共同有效会话上的边缘 P95 之差。负数表示处理组误差更小 |

[出射速度解码表](../results/phase2/tables/velocity_decoder.csv) 单独比较从各自出射速度推算印记的结果。原协议信息不足以给出出射估计时不强行代填。单因素和交互试验见 paired 和 [interactions](../results/phase2/tables/interactions.csv)。各干预量不同，不能按毫米变化直接相加。

## 3　“覆盖”有两个分母

- [区域覆盖表](../results/phase3/tables/coverage.csv) 的 coverage 是 hit 除以 eligible。位置使用面积 mm²，边缘区间使用全宽 mm。保守回退后的全样本比例和有限集合比例单列。共形阈值各按种子校准。位置与边缘分别校准，各自的边际覆盖不能当成两个同时覆盖的概率。
- [选择性判罚表](../results/phase3/tables/policy.csv) 的 coverage 是 auto 除以 n，即自动判罚比例。risk 是 wrong 除以 auto。manual 包括跨线区间、无解和需复查的球。人工复核结果未知，未假设人工必然正确。
- 把 domain 设为 ID、policy 设为 cp 即可复核 27 / 8,823。再把[距离分桶表](../results/phase3/tables/policy_bins.csv)的 bin 设为 [0,5)，对应 25 / 223。这两个分母都只包含自动判罚。
- [同自动率比较](../results/phase3/tables/matched.csv) 在相同工作量下比较策略。选取曲线上的工作点只用于报告，没有回传到开发或校准。
- [重优化 MC](../results/phase3/mc/summary.csv) 先筛 scope 为 pooled，再选 source 为 all。经验方差比以固定父球为重抽单位。5 种扰动各有 72 × 500 次全重估。其他三种 scope 是分种子记录。
- 开发与封存案例各有单独目录。先筛 scope 和 ranking，再看 rank。一个球可能同时进入误差和高置信错判两张榜。统计独立球数时按 id 去重。

## 4　定向采样是否有用

在 [阶段 4 配对表](../results/phase4/tables/pairs.csv) 中筛选 primary 为 True，treatment 为 Targeted，reference 为 Random。Reference 是按阶段 4 生成器抽样的同分布测试，Hard 是独立困难测试，Anchor 是回到阶段 3 原始分布的回归检查。三者分开报告。

[标注预算](../results/phase4/tables/budget_curve.csv) 同时给出等尝试数和等有效父球数，以及按 50% 追加和固定追加 2,000 条两条曲线。基础样本和测试球在各行之间共享。曲线点之间不能视为独立重复。估计实际成本还要加上开发挖掘的标签，参见 [消耗表](../results/phase4/tables/resolved_cost.csv) 和 [挖掘开销](../results/phase4/mining/costs.csv)。

## 5　空值和复现范围

- NA 代表空分母、不适用或达不到所选的自动率。不能填作零。距离尾桶标签里的 inf 表示开区间，不是计算输出。
- 阶段 2 至 4 的浮点数组和数值表已逐文件检查。阶段 1 的历史紧凑像素张量有单独的可见性掩码约定，见 [交换规范](interface.md)。
- 逐帧数组、机器环境和临时文件不进入 GitHub。公开版的 [索引](../results/artifact_index.json) 记录原始本地文件的摘要。压缩版校验程序只检查实际交付的子集。完整运行重建中间材料，再用一键入口的只读模式验证。
- 所有阶段均为模拟数据，原始观测不来自真实比赛。项目范围是一个已经给定的触地候选窗，没有测量全场直播里发现落地事件的召回率。
