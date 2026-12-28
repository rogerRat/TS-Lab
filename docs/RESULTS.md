# 全局实验结果索引

## gbds1225 独立实验批次

| 批次（按首次启动时间） | 研究环节 | 启动 CST | 状态 | 已有产物 |
| --- | --- | --- | --- | --- |
| [gbds1225-check1/data-contract-v1](exp/gbds1225-check1/data-contract-v1/results.md) | 原始窗口、评分公式与 T5 | 2026-12-25 23:47:37 | 已完成 | 候选 1,431,830，K=14,318，ref/tst 各 18,237，T5 20,000，跨库完整重复 327 对 |
| [gbds1225-check2/chronos-adam-pairs-v1](exp/gbds1225-check2/chronos-adam-pairs-v1/results.md) | 冻结 Adam 状态与原始梯度相似度 | 2026-12-25 23:49:27 | 试跑已完成 | 1,024 对；Adam / SGD 中位余弦 0.52217 / 0.00029 |
| [gbds1225-rq1-1/random-indices-v1](exp/gbds1225-rq1-1/random-indices-v1/results.md) | 1% 纯外部均匀随机选集 | 2026-12-25 23:50:02 | 选集已完成 | 3 份独立随机选集，各 14,318 窗 |
| [gbds1225-rq3-4/random-overlap-controls-v1](exp/gbds1225-rq3-4/random-overlap-controls-v1/results.md) | 滑窗 2×2 的随机两格 | 2026-12-25 23:50:03 | 选集已完成 | 同为 14,318 窗，普通/去重相邻重叠 1,117 / 0 |
| [gbds1225-rq1-1/chronos-zero-shot-v1](exp/gbds1225-rq1-1/chronos-zero-shot-v1/results.md) | Chronos-2 初次双域零样本 | 2026-12-25 23:50:49 | 历史试跑 | 32/32；13 分位 Loss，仅用于追溯 |
| [gbds1225-check1/chronos-projection-20k-v1](exp/gbds1225-check1/chronos-projection-20k-v1/results.md) | Chronos-2 完整 FP32 梯度与 4,096 维排序 | 2026-12-25 23:52:07 | 已完成 | BF16 投影 Spearman 0.927679，Top-1% 留存率 76.78% |
| [gbds1225-rq1-1/chronos-zero-shot-v2](exp/gbds1225-rq1-1/chronos-zero-shot-v2/results.md) | Chronos-2 九分位双域零样本 | 2026-12-25 23:53:04 | 历史试跑 | 32/32；旧口径九分位 Loss 已归档 |
| [gbds1225-check1/exact-containment-v1](exp/gbds1225-check1/exact-containment-v1/results.md) | T4 双向精确包含 | 2026-12-25 23:55:08 | 已完成 | 候选与下游双向均 0 对 |
| [gbds1225-rq1-1/chronos-zero-shot-v3](exp/gbds1225-rq1-1/chronos-zero-shot-v3/results.md) | Chronos-2 原生 13 分位 Loss 双域基线 | 2026-12-25 23:56:30 | 已完成 | 32/32，ref/tst 各 18,237 窗 |
| [gbds1225-t1/moirai-history-grid-v1](exp/gbds1225-t1/moirai-history-grid-v1/results.md) | Moirai T1 历史试跑 | 2026-12-25 23:57:51 | 部分成功 | 4/8 通过，4 格挂载失败 |
| [gbds1225-t1/moirai-history-grid-v2](exp/gbds1225-t1/moirai-history-grid-v2/results.md) | Moirai T1 修正后历史试跑 | 2026-12-25 23:59:24 | 已完成 | 8/8 通过，正式参数待冻结 |
| [gbds1225-rq1-1/chronos-sgd-warmup-smoke-v1](exp/gbds1225-rq1-1/chronos-sgd-warmup-smoke-v1/results.md) | Chronos-2 SGD 热身冒烟 | 2026-12-26 00:00:09 | 已完成 | 2 步，0/1/2 检查点 |
| [gbds1225-rq1-1/chronos-sgd-warmup-v1](exp/gbds1225-rq1-1/chronos-sgd-warmup-v1/results.md) | Chronos-2 独立纯 SGD 热身 | 2026-12-26 00:00:35 | 已完成 | 6,000 步，ckpt-0/100/500/4000/6000 均已保存 |
| [gbds1225-rq1-1/chronos-gradient-cache-v1](exp/gbds1225-rq1-1/chronos-gradient-cache-v1/results.md) | 新 SGD 梯度缓存 | 2026-12-26 00:05:53 | 已完成 | 已完成 1/1 个队列单元 |
| [gbds1225-rq1-1/chronos-random-train-v1](exp/gbds1225-rq1-1/chronos-random-train-v1/results.md) | RQ1.1 随机对照三种子 | 2026-12-26 00:06:42 | 已完成 | 每个种子完成 32 项双域评测 |
| [gbds1225-rq3-4/chronos-random-nonoverlap-train-v1](exp/gbds1225-rq3-4/chronos-random-nonoverlap-train-v1/results.md) | RQ3.4 整窗去重随机对照 | 2026-12-26 00:06:42 | 已完成 | 每个种子完成 32 项双域评测 |
| [gbds1225-queue/chronos-followups-v1](exp/gbds1225-queue/chronos-followups-v1/results.md) | 统一依赖队列 | 2026-12-26 00:16:55 | 已完成 | 1,581/1,581 完成，0 失败，12 月 27 日 12:23 CST 正常退出 |
| [gbds1225-rq1-1/chronos-full-reft-v1](exp/gbds1225-rq1-1/chronos-full-reft-v1/results.md) | 全池与安全历史基线 | 2026-12-26 00:16:57 | 已完成 | 已完成 99/99 个队列单元 |
| [gbds1225-rq1-2/chronos-union-random-v1](exp/gbds1225-rq1-2/chronos-union-random-v1/results.md) | 自然混合随机基线 | 待启动 | 已完成 | 已完成 96/96 个队列单元 |
| [gbds1225-rq1-3/chronos-exposure-reft-v1](exp/gbds1225-rq1-3/chronos-exposure-reft-v1/results.md) | 匹配本地曝光的 refT | 待启动 | 已完成 | 已完成 32/32 个队列单元 |
| [gbds1225-rq1-2/chronos-let-score-v1](exp/gbds1225-rq1-2/chronos-let-score-v1/results.md) | LETS 与 Linear 选集打分 | 待启动 | 已完成 | 已完成 1/1 个队列单元 |
| [gbds1225-rq1-2/chronos-let-training-v1](exp/gbds1225-rq1-2/chronos-let-training-v1/results.md) | LETS/Linear 纯外部与自然混合 | 待启动 | 已完成 | 已完成 576/576 个队列单元 |
| [gbds1225-rq2-1/chronos-point500-curves-v1](exp/gbds1225-rq2-1/chronos-point500-curves-v1/results.md) | 原地效用、十分位与低分剔除 | 2026-12-26 00:16:57 | 已完成 | 已完成 483/483 个队列单元 |
| [gbds1225-rq2-3/chronos-point0-score-v1](exp/gbds1225-rq2-3/chronos-point0-score-v1/results.md) | 初始检查点梯度与排序 | 待启动 | 已完成 | 已完成 1/1 个队列单元 |
| [gbds1225-rq2-3/chronos-point500-cross-v1](exp/gbds1225-rq2-3/chronos-point500-cross-v1/results.md) | 检查点起点 2×2 的补充格 | 待启动 | 已完成 | 已完成 163/163 个队列单元 |
| [gbds1225-rq3-4/chronos-let-overlap-v1](exp/gbds1225-rq3-4/chronos-let-overlap-v1/results.md) | 整窗去重与轨迹配额 | 待启动 | 已完成 | 已完成 128/128 个队列单元 |
| [gbds1225-queue/chronos-cell-smoke-v1](exp/gbds1225-queue/chronos-cell-smoke-v1/results.md) | 逐步评测及检查点冒烟 | 2026-12-26 00:17:06 | 已完成 | 两个观测点、ckpt-1.pt 与完成标记均已写入。此批次用于验证执行入口。 |
| [gbds1225-alignment/chronos-score-report-v1](exp/gbds1225-alignment/chronos-score-report-v1/results.md) | 新版对齐得分 | 2026-12-26 | 已回填 | 32 项分布与参考窗数相关性，收益用 26 项三种子配对初报 |
| [gbds1225-rq3-1/chronos-window-alignment-v1](exp/gbds1225-rq3-1/chronos-window-alignment-v1/results.md) | 新版对齐得分 | 2026-12-26 | 已完成 | 同任务单窗余弦 32/32 |
| [gbds1225-alignment/chronos-score-report-final-v1](exp/gbds1225-alignment/chronos-score-report-final-v1/results.md) | 新版对齐得分 | 2026-12-26 | 已完成 | 32 项三种子配对，1344 条逐步效用相关性 |
| [gbds1225-rq2-1/chronos-bot-half-filter-v1](exp/gbds1225-rq2-1/chronos-bot-half-filter-v1/results.md) | RQ2.1 Q2.1-6 上半区过滤 | 2026-12-28 01:57:11 | 运行中 | 32 份选集已完成，训练 8/64，活跃 4 槽。汇总依赖 64 个完成标记。 |
| [gbds1225-check1/chronos-metadata-v1](exp/gbds1225-check1/chronos-metadata-v1/results.md) | T4 数据分组、细粗领域和外部池频率 | 2026-12-28 01:59:59 | 映射已冻结 | 32 项任务分为 17 个独立数据集，细领域 76/420 对。外部池 35 个子集，领域未知 7,877 窗。 |
| [gbds1225-check1/chronos-main-table-statistics-v1](exp/gbds1225-check1/chronos-main-table-statistics-v1/results.md) | QC1-4/QC1-5 三种子配对统计 | 2026-12-28 02:00:02 | 已完成阶段统计 | 17 个独立分组，32 项等权及 28 项敏感性比较。分组 Max-Cos 对随机测试 MASE +0.49%、WQL +1.25%，两项 Holm p=1。见 summary.csv。 |
| [gbds1225-rq3-1/chronos-reference-stability-v1](exp/gbds1225-rq3-1/chronos-reference-stability-v1/results.md) | Q3.1-3/4 信噪比与参考分半 | 2026-12-28 02:01:30 | 描述性结果完成，重排已入队 | 896 行 SNR、64 行分半与历史/测试均值方向。ckpt-500 历史中位 SNR 0.00536（单窗）→ 0.43661（128 窗块），分半余弦中位 0.86526。 |
| [gbds1225-queue/chronos-post-filter-v1](exp/gbds1225-queue/chronos-post-filter-v1/results.md) | P0 后统一依赖队列 | 2026-12-28 02:03:11 | 已启动，等待 P0 | 队列注册矩阵、分半重排、32 个 wrong-ref、32 个早停、长热身两点梯度与八项微调。 |
| [gbds1225-rq2-1/chronos-wrong-ref-v1](exp/gbds1225-rq2-1/chronos-wrong-ref-v1/results.md) | Q2.1 错领域参考 Top-1% | 2026-12-28 02:06:28 | 参考映射完成，训练已入队 | 32 个不同领域 donor 与选集路径已核对，训练尚无结果。 |
| [gbds1225-rq3-1/chronos-aggregation-matrix-v1](exp/gbds1225-rq3-1/chronos-aggregation-matrix-v1/results.md) | Q3.1-1/2 多级聚合余弦矩阵 | 待启动 | 已入队 | 07/31 两任务冒烟通过。完整矩阵尚无数据。 |
| [gbds1225-rq1-3/chronos-reft-early-stop-v1](exp/gbds1225-rq1-3/chronos-reft-early-stop-v1/results.md) | Q1.3-1 历史验证早停 | 待启动 | 已入队 | 32 项时间切分检查通过，尚无训练结果。 |
| [gbds1225-rq1-2/chronos-long-warmup-score-v1](exp/gbds1225-rq1-2/chronos-long-warmup-score-v1/results.md) | Q1.2-4 长热身梯度与打分 | 待启动 | 已入队 | 已验证 4,000/6,000 步 SGD 权重存在。梯度和选集待生成。 |
| [gbds1225-rq1-2/chronos-long-warmup-training-v1](exp/gbds1225-rq1-2/chronos-long-warmup-training-v1/results.md) | Q1.2-4 长热身 8 任务微调 | 待启动 | 已入队 | 等待长热身选集，暂无训练结果。 |

逻辑顺序为 Check-1 数据与投影 → Check-2 梯度诊断 → RQ1.1 有效性基线 → RQ3.4 滑窗对照。
双模型正式主表待新 SGD 热身、正式梯度缓存、双模型补充审计、T1 参数冻结、T3 与 T4 元数据和分组。RQ2 与 RQ3 的 LETS 格暂无训练结果。

## LESS-LoRA 长热身与原生 Loss 验证

| 批次 | 工作 | 状态 | 正式结果 |
| --- | --- | --- | --- |
| [less-lora-v0-sgd-longwarm/rq8](exp/less-lora-v0-sgd-longwarm/rq8/results.md) | 固定 6,000 步长热身（ckpt-4000/6000）与完整矩阵 | 见队列启动日志 | 尚无；预定产物 `outputs/less-lora-v0-sgd-longwarm/paired.json` |
| [less-lora-v0-sgd-sgd/rq9-loss-probe](exp/less-lora-v0-sgd-sgd/rq9-loss-probe/results.md) | 2A/2B 完整 Loss 曲线 | 等待 RQ8 完成 | 尚无；预定产物 `outputs/less-lora-v0-sgd-sgd/followups/rq9-loss-probe/paired.json` |

[按研究问题浏览实验结果](exp/research-tree/README.md) · [按实际启动时间查批次](0201-实验.md#批次总表)。
每行保留一个运行批次的完整代号。路线 A 每个配置和种子各为一个正式批次。新增批次先进入待归类表，整理时按它实际回答的问题挂入分支。

## [安全历史选数怎样改善后训练](exp/research-tree/historical-selection/README.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-v0-gradient-alignment/lead-v0-gradient-alignment` | 32 任务、13 设置、三种子与共享对照 | 已完成 | 1,184 条去重结果。refT+hist-slct（RR）MASE / WQL 平均排名 6.63 / 6.47。 | [结果](exp/lead-v0-gradient-alignment/lead-v0-gradient-alignment/results.md) · `outputs/lead-v0-gradient-alignment/tables/results_by_seed.csv` |
| `lead-method-search/route-a-preflight` | 12 个评测单元，每次 32 步 | 已完成 | 12/12 组，13 次训练；最大评估任务有 6,316 个测试窗。 | [结果](exp/lead-method-search/route-a-preflight/results.md) · `outputs/lead-method-search/route-a/route-a-preflight/summary.json` |

## [外部候选保留多少](exp/research-tree/historical-selection/source-budget/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/route-a-alpha01-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.568%，WQL -0.045%。 | [结果](exp/lead-method-search/route-a-alpha01-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha01-union-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -1.401%，WQL -1.259%。 | [结果](exp/lead-method-search/route-a-alpha01-union-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-union/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha02-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.618%，WQL -0.194%。 | [结果](exp/lead-method-search/route-a-alpha02-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha02-union-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.410%，WQL -0.879%。 | [结果](exp/lead-method-search/route-a-alpha02-union-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-union/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha05-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.080%，WQL +0.188%。 | [结果](exp/lead-method-search/route-a-alpha05-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha05-union-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.076%，WQL -0.287%。 | [结果](exp/lead-method-search/route-a-alpha05-union-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-union/seed-0/by_task.csv` |
| `lead-method-search/route-a-alpha01-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.367%，WQL +0.063%。 | [结果](exp/lead-method-search/route-a-alpha01-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha01-union-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -1.467%，WQL -1.166%。 | [结果](exp/lead-method-search/route-a-alpha01-union-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-union/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha02-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE +0.009%，WQL +0.293%。 | [结果](exp/lead-method-search/route-a-alpha02-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha02-union-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.990%，WQL -0.851%。 | [结果](exp/lead-method-search/route-a-alpha02-union-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-union/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha05-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.642%，WQL -0.386%。 | [结果](exp/lead-method-search/route-a-alpha05-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha05-union-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE +0.024%，WQL +0.248%。 | [结果](exp/lead-method-search/route-a-alpha05-union-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-union/seed-1/by_task.csv` |
| `lead-method-search/route-a-alpha01-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.146%，WQL +0.075%。 | [结果](exp/lead-method-search/route-a-alpha01-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-alpha01-union-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -1.283%，WQL -1.487%。 | [结果](exp/lead-method-search/route-a-alpha01-union-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha01-union/seed-2/by_task.csv` |
| `lead-method-search/route-a-alpha02-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE +0.460%，WQL +0.775%。 | [结果](exp/lead-method-search/route-a-alpha02-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-alpha02-union-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -1.011%，WQL -0.614%。 | [结果](exp/lead-method-search/route-a-alpha02-union-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha02-union/seed-2/by_task.csv` |
| `lead-method-search/route-a-alpha05-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.048%，WQL -0.042%。 | [结果](exp/lead-method-search/route-a-alpha05-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-alpha05-union-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.229%，WQL +0.007%。 | [结果](exp/lead-method-search/route-a-alpha05-union-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-alpha05-union/seed-2/by_task.csv` |
| `lead-method-search/p0-union-controls` | 32 任务 × 3 种子 × 5 新方法 | 已完成 | 480/480。1% RR 对 1% random 为 −0.198% / −0.314%，区间均跨零；亚 1% 各点均值高于 1%；10% RR 固定 9.375% 历史为 +0.024% / +0.560%。 | [结果](exp/lead-method-search/p0-union-controls/results.md) · `outputs/lead-method-search/p0-union-controls/summary.csv` |

## [历史窗口应看到多少次](exp/research-tree/historical-selection/history-exposure/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/route-a-diagnostics` | 32 任务，前置诊断 | 已完成 | 32/32，零训练。原 10% 联合池的历史实际抽样份额中位数为 1.184%。 | [结果](exp/lead-method-search/route-a-diagnostics/results.md) · `outputs/lead-method-search/route-a/route-a-diagnostics/by_task.csv` |
| `lead-method-search/route-a-mix10-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.597%，WQL -0.469%。 | [结果](exp/lead-method-search/route-a-mix10-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-mix10-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-mix25-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -1.297%，WQL -0.675%。 | [结果](exp/lead-method-search/route-a-mix25-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-mix25-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-mix50-hist-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.486%，WQL +0.154%。 | [结果](exp/lead-method-search/route-a-mix50-hist-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-mix50-hist/seed-0/by_task.csv` |
| `lead-method-search/route-a-mix-rand10-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.885%，WQL -0.220%。 | [结果](exp/lead-method-search/route-a-mix-rand10-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-mix-rand10/seed-0/by_task.csv` |
| `lead-method-search/route-a-mix10-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.525%，WQL +0.247%。 | [结果](exp/lead-method-search/route-a-mix10-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-mix10-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-mix25-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.839%，WQL -0.083%。 | [结果](exp/lead-method-search/route-a-mix25-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-mix25-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-mix50-hist-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.099%，WQL +0.808%。 | [结果](exp/lead-method-search/route-a-mix50-hist-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-mix50-hist/seed-1/by_task.csv` |
| `lead-method-search/route-a-mix-rand10-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -1.054%，WQL -0.411%。 | [结果](exp/lead-method-search/route-a-mix-rand10-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-mix-rand10/seed-1/by_task.csv` |
| `lead-method-search/route-a-mix10-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.472%，WQL +0.516%。 | [结果](exp/lead-method-search/route-a-mix10-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-mix10-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-mix25-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -1.268%，WQL -0.259%。 | [结果](exp/lead-method-search/route-a-mix25-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-mix25-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-mix50-hist-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.807%，WQL +0.579%。 | [结果](exp/lead-method-search/route-a-mix50-hist-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-mix50-hist/seed-2/by_task.csv` |
| `lead-method-search/route-a-mix-rand10-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.466%，WQL +1.421%。 | [结果](exp/lead-method-search/route-a-mix-rand10-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-mix-rand10/seed-2/by_task.csv` |
| `lead-method-search/p0-gradient-weight-audit` | 32 任务，零训练 | 已完成 | CPU 零训练。NMS-RR / random 原始范数 P50 为 112.26 / 81.12。历史窗 ≥2,960 的 12 项任务中，均匀联合相对固定配比为 −1.313% / −2.009%。 | [结果](exp/lead-method-search/p0-gradient-weight-audit/results.md) · `outputs/lead-method-search/p0-gradient-weight-audit/weight_bins.csv` |

## [梯度选数能否拉开同预算随机选集](exp/research-tree/historical-selection/selection-quality/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/p0-rr-cosine-overlap` | 历史余弦及源窗重叠诊断 | 已完成 | 32/32。RR / random 最高余弦 P50 为 0.544 / 0.360，有重叠邻窗 57.88% / 14.40%。 | [结果](exp/lead-method-search/p0-rr-cosine-overlap/results.md) · `outputs/lead-method-search/p0-rr-cosine-overlap/summary.json` |
| `lead-method-search/p0-temporal-nms-rr` | 32 任务 × 3 种子，配对原 RR 和 random | 已完成 | 96/96，零同轨迹重叠。相对原 RR 为 +0.153% / +0.016%，相对 random 为 −0.067% / −0.321%，四项区间均跨零。 | [结果](exp/lead-method-search/p0-temporal-nms-rr/results.md) · `outputs/lead-method-search/p0-temporal-nms-rr/summary.csv` |
| `lead-method-search/p0-fullgrad-pressure` | 9 任务 × 3 种子，1% 等预算与 P0 random 配对 | 已完成 | 27/27，9 任务 × 3 种子。相对 1% random，MASE −0.391%、WQL −0.457%，两项区间均跨零。 | [结果](exp/lead-method-search/p0-fullgrad-pressure/results.md) · `outputs/lead-method-search/p0-fullgrad-pressure/summary.csv` |

## [参考专家怎样组织](exp/research-tree/historical-selection/reference-experts/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/route-a-expert-km08-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE +0.121%，WQL +0.167%。 | [结果](exp/lead-method-search/route-a-expert-km08-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km08/seed-0/by_task.csv` |
| `lead-method-search/route-a-expert-km16-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.205%，WQL +0.060%。 | [结果](exp/lead-method-search/route-a-expert-km16-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km16/seed-0/by_task.csv` |
| `lead-method-search/route-a-expert-block04-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.367%，WQL -0.361%。 | [结果](exp/lead-method-search/route-a-expert-block04-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block04/seed-0/by_task.csv` |
| `lead-method-search/route-a-expert-block08-seed-0` | 32 任务，种子 0 | 已完成 | 32/32，MASE -0.982%，WQL -0.929%。 | [结果](exp/lead-method-search/route-a-expert-block08-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block08/seed-0/by_task.csv` |
| `lead-method-search/route-a-expert-km08-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.471%，WQL +0.034%。 | [结果](exp/lead-method-search/route-a-expert-km08-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km08/seed-1/by_task.csv` |
| `lead-method-search/route-a-expert-km16-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.808%，WQL -0.543%。 | [结果](exp/lead-method-search/route-a-expert-km16-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km16/seed-1/by_task.csv` |
| `lead-method-search/route-a-expert-block04-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -0.944%，WQL -1.117%。 | [结果](exp/lead-method-search/route-a-expert-block04-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block04/seed-1/by_task.csv` |
| `lead-method-search/route-a-expert-block08-seed-1` | 32 任务，种子 1 | 已完成 | 32/32，MASE -1.521%，WQL -1.162%。 | [结果](exp/lead-method-search/route-a-expert-block08-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block08/seed-1/by_task.csv` |
| `lead-method-search/route-a-expert-km08-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.543%，WQL -0.219%。 | [结果](exp/lead-method-search/route-a-expert-km08-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km08/seed-2/by_task.csv` |
| `lead-method-search/route-a-expert-km16-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -0.597%，WQL -0.134%。 | [结果](exp/lead-method-search/route-a-expert-km16-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-expert-km16/seed-2/by_task.csv` |
| `lead-method-search/route-a-expert-block04-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -1.215%，WQL -1.247%。 | [结果](exp/lead-method-search/route-a-expert-block04-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block04/seed-2/by_task.csv` |
| `lead-method-search/route-a-expert-block08-seed-2` | 32 任务，种子 2 | 已完成 | 32/32，MASE -1.033%，WQL -0.858%。 | [结果](exp/lead-method-search/route-a-expert-block08-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-expert-block08/seed-2/by_task.csv` |

## [内积的符号有什么作用](exp/research-tree/test-reference/score-sign/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/tst-slct-abs` | 32 任务 × 3 种子，测试参考符号消融 | 已完成 | 96/96。胜有符号测试 RR 的任务数为 MASE 2、WQL 3。 | [结果](exp/lead-method-search/tst-slct-abs/results.md) · `outputs/lead-method-search/tst-slct-abs/by_seed.csv` |

## [参考目标分开后还有多少收益](exp/research-tree/test-reference/target-separation/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/tst-absplit-slct` | 32 任务 × 3 种子 × 2 折，对侧评估 | 已完成 | 96 组配对、192 次微调。相对历史 RR 为 +1.14% MASE、+1.98% WQL。 | [结果](exp/lead-method-search/tst-absplit-slct/results.md) · `outputs/lead-method-search/tst-absplit-slct/by_seed.csv` |
| `lead-method-search/route-a-cross02-seed-0` | 32 任务，种子 0，两折独立微调 | 已完成 | 32/32，MASE +0.771%，WQL +1.317%。 | [结果](exp/lead-method-search/route-a-cross02-seed-0/results.md) · `outputs/lead-method-search/route-a/route-a-cross02/seed-0/by_task.csv` |
| `lead-method-search/route-a-cross02-seed-1` | 32 任务，种子 1，两折独立微调 | 已完成 | 32/32，MASE +0.651%，WQL +1.462%。 | [结果](exp/lead-method-search/route-a-cross02-seed-1/results.md) · `outputs/lead-method-search/route-a/route-a-cross02/seed-1/by_task.csv` |
| `lead-method-search/route-a-cross02-seed-2` | 32 任务，种子 2，两折独立微调 | 已完成 | 32/32，MASE +0.654%，WQL +1.411%。 | [结果](exp/lead-method-search/route-a-cross02-seed-2/results.md) · `outputs/lead-method-search/route-a/route-a-cross02/seed-2/by_task.csv` |

## [梯度与选集能否解释任务差异](exp/research-tree/test-reference/gradient-alignment/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/tst-absplit-grad-align` | 32 任务，零训练投影梯度与选集诊断 | 已完成 | 32/32。余弦差中位数 −0.0723，11/32 项为正。 | [结果](exp/lead-method-search/tst-absplit-grad-align/results.md) · `outputs/lead-method-search/tst-absplit-grad-align/by_task.csv` |

## [近期加权与评分外推](exp/research-tree/future-proxies/score-forecasting/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/extfut-pilot` | 8 任务，先导及三种子扩展 | 已完成 | 48 组先导纳入 144 组三种子结果。三种子 recency/linear 相对同选法基线 −1.791% MASE、−2.145% WQL。 | [结果](exp/lead-method-search/extfut-pilot/results.md) · `outputs/lead-method-search/extfut-pilot/three-seed/per-task.csv` |

## [检索后续窗口和代理推演](exp/research-tree/future-proxies/retrieval-and-teacher/results.md)

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
| `lead-method-search/lead-method-search` | 旧伪未来先导及全量扩展 | retfut 退役，pxyfut 暂停 | 先导 32/384 组（各 16），全量追加中断。正式旧指标已清理。 | [结果](exp/lead-method-search/lead-method-search/results.md) |

## 待归类批次

| 批次完整代号 | 工作 | 状态 | 实际指标 | 结果文档与原始产物 |
| --- | --- | --- | --- | --- |
<!-- BATCH ROWS END -->

<!-- less-lora:begin -->
## [Chronos-2 LoRA 梯度选数与机理诊断](exp/less-lora/README.md)

| 批次完整代号 | 工作内容 | 状态 | 实际结果 | 原始产物 |
| --- | --- | --- | --- | --- |
| `less-lora/s00-lora-calib` | LoRA 秩与学习率标定 | 已完成 | r=16, lr=0.0002, LoRA/full=0.82485 | [实际结果](exp/less-lora/s00-lora-calib/results.md) / `outputs/less-lora/s00-lora-calib/grid.json` |
| `less-lora/formal-pilot` | 缩小规模 TIME/FEV 端到端试跑 | 已完成 | 30/30, 117.3 s | [实际结果](exp/less-lora/formal-pilot/results.md) / `outputs/less-lora/formal-pilot/status.json` |
| `less-lora/s00-warmup-selfcos` | 通用池热身与相邻检查点同窗自余弦 | 已完成 | 0-100 cosine=0.2789, 100-500 cosine=0.3064, 500-1000 cosine=0.4116 | [实际结果](exp/less-lora/s00-warmup-selfcos/results.md) / `outputs/less-lora/s00-warmup-selfcos/selfcos.json` |
| `less-lora/s01-grad-cache` | 双检查点候选与参考的 Adam 更新投影缓存 | 已完成 | 1,597,249 windows/ckpt | [实际结果](exp/less-lora/s01-grad-cache/results.md) / `outputs/less-lora/s01-grad-cache/ckpt-500/manifest.json` |
| `less-lora/s01-grad-audit` | 任务内、历史到测试及元数据领域梯度审计 | 已完成 | 32 tasks/ckpt | [实际结果](exp/less-lora/s01-grad-audit/results.md) / `outputs/less-lora/s01-grad-audit/ckpt-500.json` |
| `less-lora/formal-scale-pilot` | 正式预算和步数的单元试跑 | 已完成 | 6/6 | [实际结果](exp/less-lora/formal-scale-pilot/results.md) / `outputs/less-lora/formal-scale-pilot/summary.json` |
| `less-lora/s1-base-zeroshot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-zeroshot / 种子 0 | 旧队列已停止，完成单元可复用 | 22/32 / MASE=0.69762, WQL=0.09932 | [实际结果](exp/less-lora/s1-base-zeroshot-seed-0/results.md) / `outputs/less-lora/s1-base-zeroshot-seed-0` |
| `less-lora/s1-base-zeroshot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-zeroshot / 种子 1 | 旧队列已停止，完成单元可复用 | 2/32 / MASE=0.91896, WQL=0.08376 | [实际结果](exp/less-lora/s1-base-zeroshot-seed-1/results.md) / `outputs/less-lora/s1-base-zeroshot-seed-1` |
| `less-lora/s1-base-zeroshot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-zeroshot / 种子 2 | 旧队列已停止，完成单元可复用 | 2/32 / MASE=0.91896, WQL=0.08376 | [实际结果](exp/less-lora/s1-base-zeroshot-seed-2/results.md) / `outputs/less-lora/s1-base-zeroshot-seed-2` |
| `less-lora/s1-base-reft-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-reft / 种子 0 | 旧队列已停止，完成单元可复用 | 21/32 / MASE=0.68529, WQL=0.10689 | [实际结果](exp/less-lora/s1-base-reft-seed-0/results.md) / `outputs/less-lora/s1-base-reft-seed-0` |
| `less-lora/s1-base-reft-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-reft / 种子 1 | 旧队列已停止，完成单元可复用 | 2/32 / MASE=0.91814, WQL=0.08738 | [实际结果](exp/less-lora/s1-base-reft-seed-1/results.md) / `outputs/less-lora/s1-base-reft-seed-1` |
| `less-lora/s1-base-reft-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-reft / 种子 2 | 旧队列已停止，完成单元可复用 | 2/32 / MASE=0.91656, WQL=0.08761 | [实际结果](exp/less-lora/s1-base-reft-seed-2/results.md) / `outputs/less-lora/s1-base-reft-seed-2` |
| `less-lora/s1-base-tstt-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-tstt / 种子 0 | 旧队列已停止，完成单元可复用 | 21/32 / MASE=0.18694, WQL=0.01512 | [实际结果](exp/less-lora/s1-base-tstt-seed-0/results.md) / `outputs/less-lora/s1-base-tstt-seed-0` |
| `less-lora/s1-base-tstt-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-tstt / 种子 1 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.71614, WQL=0.07521 | [实际结果](exp/less-lora/s1-base-tstt-seed-1/results.md) / `outputs/less-lora/s1-base-tstt-seed-1` |
| `less-lora/s1-base-tstt-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-tstt / 种子 2 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.71376, WQL=0.07501 | [实际结果](exp/less-lora/s1-base-tstt-seed-2/results.md) / `outputs/less-lora/s1-base-tstt-seed-2` |
| `less-lora/s1-base-full-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-full / 种子 0 | 旧队列已停止，完成单元可复用 | 21/32 / MASE=0.69262, WQL=0.09828 | [实际结果](exp/less-lora/s1-base-full-seed-0/results.md) / `outputs/less-lora/s1-base-full-seed-0` |
| `less-lora/s1-base-full-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-full / 种子 1 | 旧队列已停止，完成单元可复用 | 暂无正式结果。 | [实际结果](exp/less-lora/s1-base-full-seed-1/results.md) / `outputs/less-lora/s1-base-full-seed-1` |
| `less-lora/s1-base-full-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-full / 种子 2 | 旧队列已停止，完成单元可复用 | 暂无正式结果。 | [实际结果](exp/less-lora/s1-base-full-seed-2/results.md) / `outputs/less-lora/s1-base-full-seed-2` |
| `less-lora/s1-base-slct-rand-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-slct-rand / 种子 0 | 旧队列已停止，完成单元可复用 | 21/32 / MASE=0.69414, WQL=0.09720 | [实际结果](exp/less-lora/s1-base-slct-rand-seed-0/results.md) / `outputs/less-lora/s1-base-slct-rand-seed-0` |
| `less-lora/s1-base-slct-rand-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-slct-rand / 种子 1 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.88042, WQL=0.13019 | [实际结果](exp/less-lora/s1-base-slct-rand-seed-1/results.md) / `outputs/less-lora/s1-base-slct-rand-seed-1` |
| `less-lora/s1-base-slct-rand-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-slct-rand / 种子 2 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.88574, WQL=0.13057 | [实际结果](exp/less-lora/s1-base-slct-rand-seed-2/results.md) / `outputs/less-lora/s1-base-slct-rand-seed-2` |
| `less-lora/s1-base-union-rand-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-union-rand / 种子 0 | 旧队列已停止，完成单元可复用 | 21/32 / MASE=0.67063, WQL=0.09529 | [实际结果](exp/less-lora/s1-base-union-rand-seed-0/results.md) / `outputs/less-lora/s1-base-union-rand-seed-0` |
| `less-lora/s1-base-union-rand-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-union-rand / 种子 1 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.87599, WQL=0.13206 | [实际结果](exp/less-lora/s1-base-union-rand-seed-1/results.md) / `outputs/less-lora/s1-base-union-rand-seed-1` |
| `less-lora/s1-base-union-rand-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-base-union-rand / 种子 2 | 旧队列已停止，完成单元可复用 | 1/32 / MASE=0.88049, WQL=0.13604 | [实际结果](exp/less-lora/s1-base-union-rand-seed-2/results.md) / `outputs/less-lora/s1-base-union-rand-seed-2` |
| `less-lora/s1-slct-hist-rr-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.68860, WQL=0.09604 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-seed-0/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-seed-0` |
| `less-lora/s1-slct-hist-rr-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 5/32 / MASE=0.68152, WQL=0.03468 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-seed-1/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-seed-1` |
| `less-lora/s1-slct-hist-rr-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 5/32 / MASE=0.69247, WQL=0.03555 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-seed-2/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-seed-2` |
| `less-lora/s1-slct-hist-rr-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.69918, WQL=0.09435 | [实际结果](exp/less-lora/s1-slct-hist-rr-dot-seed-0/results.md) / `outputs/less-lora/s1-slct-hist-rr-dot-seed-0` |
| `less-lora/s1-slct-hist-rr-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 4/32 / MASE=0.77810, WQL=0.03370 | [实际结果](exp/less-lora/s1-slct-hist-rr-dot-seed-1/results.md) / `outputs/less-lora/s1-slct-hist-rr-dot-seed-1` |
| `less-lora/s1-slct-hist-rr-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 4/32 / MASE=0.76658, WQL=0.03301 | [实际结果](exp/less-lora/s1-slct-hist-rr-dot-seed-2/results.md) / `outputs/less-lora/s1-slct-hist-rr-dot-seed-2` |
| `less-lora/s1-slct-hist-linear-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.68318, WQL=0.09564 | [实际结果](exp/less-lora/s1-slct-hist-linear-cos-seed-0/results.md) / `outputs/less-lora/s1-slct-hist-linear-cos-seed-0` |
| `less-lora/s1-slct-hist-linear-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 3/32 / MASE=0.77648, WQL=0.02193 | [实际结果](exp/less-lora/s1-slct-hist-linear-cos-seed-1/results.md) / `outputs/less-lora/s1-slct-hist-linear-cos-seed-1` |
| `less-lora/s1-slct-hist-linear-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 3/32 / MASE=0.76916, WQL=0.02185 | [实际结果](exp/less-lora/s1-slct-hist-linear-cos-seed-2/results.md) / `outputs/less-lora/s1-slct-hist-linear-cos-seed-2` |
| `less-lora/s1-slct-hist-linear-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.70342, WQL=0.10317 | [实际结果](exp/less-lora/s1-slct-hist-linear-dot-seed-0/results.md) / `outputs/less-lora/s1-slct-hist-linear-dot-seed-0` |
| `less-lora/s1-slct-hist-linear-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 2/32 / MASE=0.73561, WQL=0.02837 | [实际结果](exp/less-lora/s1-slct-hist-linear-dot-seed-1/results.md) / `outputs/less-lora/s1-slct-hist-linear-dot-seed-1` |
| `less-lora/s1-slct-hist-linear-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-linear-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 2/32 / MASE=0.73027, WQL=0.02828 | [实际结果](exp/less-lora/s1-slct-hist-linear-dot-seed-2/results.md) / `outputs/less-lora/s1-slct-hist-linear-dot-seed-2` |
| `less-lora/s1-slct-tst-rr-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.61137, WQL=0.08114 | [实际结果](exp/less-lora/s1-slct-tst-rr-cos-seed-0/results.md) / `outputs/less-lora/s1-slct-tst-rr-cos-seed-0` |
| `less-lora/s1-slct-tst-rr-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 2/32 / MASE=0.72400, WQL=0.02750 | [实际结果](exp/less-lora/s1-slct-tst-rr-cos-seed-1/results.md) / `outputs/less-lora/s1-slct-tst-rr-cos-seed-1` |
| `less-lora/s1-slct-tst-rr-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 2/32 / MASE=0.71792, WQL=0.02732 | [实际结果](exp/less-lora/s1-slct-tst-rr-cos-seed-2/results.md) / `outputs/less-lora/s1-slct-tst-rr-cos-seed-2` |
| `less-lora/s1-slct-tst-rr-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.65337, WQL=0.08755 | [实际结果](exp/less-lora/s1-slct-tst-rr-dot-seed-0/results.md) / `outputs/less-lora/s1-slct-tst-rr-dot-seed-0` |
| `less-lora/s1-slct-tst-rr-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 1/32 / MASE=0.99482, WQL=0.04179 | [实际结果](exp/less-lora/s1-slct-tst-rr-dot-seed-1/results.md) / `outputs/less-lora/s1-slct-tst-rr-dot-seed-1` |
| `less-lora/s1-slct-tst-rr-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-rr-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 1/32 / MASE=0.99156, WQL=0.04152 | [实际结果](exp/less-lora/s1-slct-tst-rr-dot-seed-2/results.md) / `outputs/less-lora/s1-slct-tst-rr-dot-seed-2` |
| `less-lora/s1-slct-tst-linear-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.68359, WQL=0.09559 | [实际结果](exp/less-lora/s1-slct-tst-linear-cos-seed-0/results.md) / `outputs/less-lora/s1-slct-tst-linear-cos-seed-0` |
| `less-lora/s1-slct-tst-linear-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-tst-linear-cos-seed-1/results.md) / `outputs/less-lora/s1-slct-tst-linear-cos-seed-1` |
| `less-lora/s1-slct-tst-linear-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-tst-linear-cos-seed-2/results.md) / `outputs/less-lora/s1-slct-tst-linear-cos-seed-2` |
| `less-lora/s1-slct-tst-linear-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66801, WQL=0.09319 | [实际结果](exp/less-lora/s1-slct-tst-linear-dot-seed-0/results.md) / `outputs/less-lora/s1-slct-tst-linear-dot-seed-0` |
| `less-lora/s1-slct-tst-linear-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-tst-linear-dot-seed-1/results.md) / `outputs/less-lora/s1-slct-tst-linear-dot-seed-1` |
| `less-lora/s1-slct-tst-linear-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-tst-linear-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-tst-linear-dot-seed-2/results.md) / `outputs/less-lora/s1-slct-tst-linear-dot-seed-2` |
| `less-lora/s1-union-hist-rr-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66743, WQL=0.09559 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-seed-0/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-seed-0` |
| `less-lora/s1-union-hist-rr-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-seed-1/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-seed-1` |
| `less-lora/s1-union-hist-rr-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-seed-2/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-seed-2` |
| `less-lora/s1-union-hist-rr-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.67010, WQL=0.09370 | [实际结果](exp/less-lora/s1-union-hist-rr-dot-seed-0/results.md) / `outputs/less-lora/s1-union-hist-rr-dot-seed-0` |
| `less-lora/s1-union-hist-rr-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-dot-seed-1/results.md) / `outputs/less-lora/s1-union-hist-rr-dot-seed-1` |
| `less-lora/s1-union-hist-rr-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-dot-seed-2/results.md) / `outputs/less-lora/s1-union-hist-rr-dot-seed-2` |
| `less-lora/s1-union-hist-linear-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66420, WQL=0.09563 | [实际结果](exp/less-lora/s1-union-hist-linear-cos-seed-0/results.md) / `outputs/less-lora/s1-union-hist-linear-cos-seed-0` |
| `less-lora/s1-union-hist-linear-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-linear-cos-seed-1/results.md) / `outputs/less-lora/s1-union-hist-linear-cos-seed-1` |
| `less-lora/s1-union-hist-linear-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-linear-cos-seed-2/results.md) / `outputs/less-lora/s1-union-hist-linear-cos-seed-2` |
| `less-lora/s1-union-hist-linear-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66616, WQL=0.09653 | [实际结果](exp/less-lora/s1-union-hist-linear-dot-seed-0/results.md) / `outputs/less-lora/s1-union-hist-linear-dot-seed-0` |
| `less-lora/s1-union-hist-linear-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-linear-dot-seed-1/results.md) / `outputs/less-lora/s1-union-hist-linear-dot-seed-1` |
| `less-lora/s1-union-hist-linear-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-linear-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-linear-dot-seed-2/results.md) / `outputs/less-lora/s1-union-hist-linear-dot-seed-2` |
| `less-lora/s1-union-tst-rr-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.61511, WQL=0.08341 | [实际结果](exp/less-lora/s1-union-tst-rr-cos-seed-0/results.md) / `outputs/less-lora/s1-union-tst-rr-cos-seed-0` |
| `less-lora/s1-union-tst-rr-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-rr-cos-seed-1/results.md) / `outputs/less-lora/s1-union-tst-rr-cos-seed-1` |
| `less-lora/s1-union-tst-rr-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-rr-cos-seed-2/results.md) / `outputs/less-lora/s1-union-tst-rr-cos-seed-2` |
| `less-lora/s1-union-tst-rr-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.62402, WQL=0.08456 | [实际结果](exp/less-lora/s1-union-tst-rr-dot-seed-0/results.md) / `outputs/less-lora/s1-union-tst-rr-dot-seed-0` |
| `less-lora/s1-union-tst-rr-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-rr-dot-seed-1/results.md) / `outputs/less-lora/s1-union-tst-rr-dot-seed-1` |
| `less-lora/s1-union-tst-rr-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-rr-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-rr-dot-seed-2/results.md) / `outputs/less-lora/s1-union-tst-rr-dot-seed-2` |
| `less-lora/s1-union-tst-linear-cos-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-cos / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66522, WQL=0.09514 | [实际结果](exp/less-lora/s1-union-tst-linear-cos-seed-0/results.md) / `outputs/less-lora/s1-union-tst-linear-cos-seed-0` |
| `less-lora/s1-union-tst-linear-cos-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-cos / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-linear-cos-seed-1/results.md) / `outputs/less-lora/s1-union-tst-linear-cos-seed-1` |
| `less-lora/s1-union-tst-linear-cos-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-cos / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-linear-cos-seed-2/results.md) / `outputs/less-lora/s1-union-tst-linear-cos-seed-2` |
| `less-lora/s1-union-tst-linear-dot-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-dot / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.64329, WQL=0.08900 | [实际结果](exp/less-lora/s1-union-tst-linear-dot-seed-0/results.md) / `outputs/less-lora/s1-union-tst-linear-dot-seed-0` |
| `less-lora/s1-union-tst-linear-dot-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-dot / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-linear-dot-seed-1/results.md) / `outputs/less-lora/s1-union-tst-linear-dot-seed-1` |
| `less-lora/s1-union-tst-linear-dot-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-tst-linear-dot / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-tst-linear-dot-seed-2/results.md) / `outputs/less-lora/s1-union-tst-linear-dot-seed-2` |
| `less-lora/s1-slct-hist-rr-cos-ckpt100-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos-ckpt100 / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.68111, WQL=0.09375 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-0/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-0` |
| `less-lora/s1-slct-hist-rr-cos-ckpt100-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos-ckpt100 / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-1/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-1` |
| `less-lora/s1-slct-hist-rr-cos-ckpt100-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-slct-hist-rr-cos-ckpt100 / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-2/results.md) / `outputs/less-lora/s1-slct-hist-rr-cos-ckpt100-seed-2` |
| `less-lora/s1-union-hist-rr-cos-ckpt100-seed-0` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos-ckpt100 / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 20/32 / MASE=0.66405, WQL=0.09393 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-ckpt100-seed-0/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-ckpt100-seed-0` |
| `less-lora/s1-union-hist-rr-cos-ckpt100-seed-1` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos-ckpt100 / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-ckpt100-seed-1/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-ckpt100-seed-1` |
| `less-lora/s1-union-hist-rr-cos-ckpt100-seed-2` | 六个基线、四维因子矩阵和单检查点消融 / s1-union-hist-rr-cos-ckpt100 / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s1-union-hist-rr-cos-ckpt100-seed-2/results.md) / `outputs/less-lora/s1-union-hist-rr-cos-ckpt100-seed-2` |
| `less-lora/s2-ab-signed-seed-0` | 纯外部 rr-cos 等容量诊断 / s2-ab-signed / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 19/32 / tst-same-fold MASE=0.60255, WQL=0.07876 / tst-cross-fold MASE=0.72927, WQL=0.10547 | [实际结果](exp/less-lora/s2-ab-signed-seed-0/results.md) / `outputs/less-lora/s2-ab-signed-seed-0` |
| `less-lora/s2-ab-signed-seed-1` | 纯外部 rr-cos 等容量诊断 / s2-ab-signed / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-ab-signed-seed-1/results.md) / `outputs/less-lora/s2-ab-signed-seed-1` |
| `less-lora/s2-ab-signed-seed-2` | 纯外部 rr-cos 等容量诊断 / s2-ab-signed / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-ab-signed-seed-2/results.md) / `outputs/less-lora/s2-ab-signed-seed-2` |
| `less-lora/s2-ab-abs-seed-0` | 纯外部 rr-cos 等容量诊断 / s2-ab-abs / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 19/32 / tst-abs MASE=0.60878, WQL=0.08034 | [实际结果](exp/less-lora/s2-ab-abs-seed-0/results.md) / `outputs/less-lora/s2-ab-abs-seed-0` |
| `less-lora/s2-ab-abs-seed-1` | 纯外部 rr-cos 等容量诊断 / s2-ab-abs / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-ab-abs-seed-1/results.md) / `outputs/less-lora/s2-ab-abs-seed-1` |
| `less-lora/s2-ab-abs-seed-2` | 纯外部 rr-cos 等容量诊断 / s2-ab-abs / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-ab-abs-seed-2/results.md) / `outputs/less-lora/s2-ab-abs-seed-2` |
| `less-lora/s2-hist-recent-n-seed-0` | 纯外部 rr-cos 等容量诊断 / s2-hist-recent-n / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 19/32 / MASE=0.72419, WQL=0.10412 | [实际结果](exp/less-lora/s2-hist-recent-n-seed-0/results.md) / `outputs/less-lora/s2-hist-recent-n-seed-0` |
| `less-lora/s2-hist-recent-n-seed-1` | 纯外部 rr-cos 等容量诊断 / s2-hist-recent-n / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-hist-recent-n-seed-1/results.md) / `outputs/less-lora/s2-hist-recent-n-seed-1` |
| `less-lora/s2-hist-recent-n-seed-2` | 纯外部 rr-cos 等容量诊断 / s2-hist-recent-n / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-hist-recent-n-seed-2/results.md) / `outputs/less-lora/s2-hist-recent-n-seed-2` |
| `less-lora/s2-hist-early-n-seed-0` | 纯外部 rr-cos 等容量诊断 / s2-hist-early-n / 种子 0 | 已废弃（双侧 Adam 参考梯度错误） | 19/32 / MASE=0.70344, WQL=0.09986 | [实际结果](exp/less-lora/s2-hist-early-n-seed-0/results.md) / `outputs/less-lora/s2-hist-early-n-seed-0` |
| `less-lora/s2-hist-early-n-seed-1` | 纯外部 rr-cos 等容量诊断 / s2-hist-early-n / 种子 1 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-hist-early-n-seed-1/results.md) / `outputs/less-lora/s2-hist-early-n-seed-1` |
| `less-lora/s2-hist-early-n-seed-2` | 纯外部 rr-cos 等容量诊断 / s2-hist-early-n / 种子 2 | 已废弃（双侧 Adam 参考梯度错误） | 暂无正式结果。 | [实际结果](exp/less-lora/s2-hist-early-n-seed-2/results.md) / `outputs/less-lora/s2-hist-early-n-seed-2` |
<!-- less-lora:end -->

## LESS-LoRA 原始梯度补充实验

| 批次 | 工作 | 状态 | 结果文件 |
| --- | --- | --- | --- |
| `less-lora/s01-raw-linear-audit` | 32 任务原始均值余弦与三路 Linear-Cos | 已启动参考梯度计算 | [设计](exp/less-lora/s01-raw-linear-audit/exp.md) · [结果索引](exp/less-lora/s01-raw-linear-audit/results.md) |

<!-- less-lora-v0:begin -->
## LESS-LoRA v0

| 批次 | 启动时间 | 状态 | 实际结果 |
| --- | --- | --- | --- |
| [`less-lora-v0/adam-sgd`](exp/less-lora-v0/adam-sgd/results.md) | 2026-12-08T18:52:28+08:00 | 已完成 / complete | 候选符号检查已通过 / 333,432 个参考窗投影已完成 / 梯度几何检查已完成 / 评分与重放 32/32 / hist-linear-cos=5.99%, hist-rr-cos=8.51%, tst-linear-cos=3.20%, tst-rr-cos=6.45% / 已完成种子 0, 1, 2 |
<!-- less-lora-v0:end -->

### LESS-LoRA v0 追加批次

| 批次 | 逻辑归属与方法 | 入队时间 / 次序 | 状态 | 实际结果 |
| --- | --- | --- | --- | --- |
| [`less-lora-v0/hist-uniform-n`](exp/less-lora-v0/hist-uniform-n/results.md) | RQ2 全跨度等量历史 | 2026-12-09T14:34:54+08:00 / 1 | 已完成（96/96） | 32 项任务双对照配对汇总已生成 / `outputs/less-lora-v0/followups/hist-uniform-n/paired.json` |
| [`less-lora-v0/hist-block-cos`](exp/less-lora-v0/hist-block-cos/results.md) | RQ4 双侧块级聚合 B=16、32 | 2026-12-09T14:34:54+08:00 / 2 | 已完成（384/384） | 联合 B=16 相对随机 WQL −1.02%，95% 区间 [−2.15%, −0.01%] / `outputs/less-lora-v0/followups/hist-block-cos/paired.json` |
| [`less-lora-v0/hist-block-diagnostics`](exp/less-lora-v0/hist-block-diagnostics/results.md) | RQ5 候选共享方向、参考几何与选集覆盖 | 2026-12-10T00:35:18+08:00 / 3 | 已完成（3/3，零训练） | 三项离线检查完成。中心化后选集重合降至 9.57%／9.63%，块级独立轨迹均值约 391／223 / `outputs/less-lora-v0/followups/hist-block-diagnostics/diversity.json` |
| [`less-lora-v0/hist-block-cos-b128`](exp/less-lora-v0/hist-block-cos-b128/results.md) | RQ4 Adam / SGD 双侧块级聚合 B=128 | 2026-12-10T01:55:52+08:00 / 4 | 已完成 | 192 个单元，`paired-b128.json` |
| [`less-lora-v0-sgd-sgd/rq6`](exp/less-lora-v0-sgd-sgd/rq6/results.md) | RQ6 双侧原始梯度与纯 SGD 微调 | 2026-12-10T03:26:52+08:00 / 5 | 已完成 | 1,056 个单元，`outputs/less-lora-v0-sgd-sgd/paired.json` |
| [`less-lora-v0-sgd-sgd/rq7-mechanism`](exp/less-lora-v0-sgd-sgd/rq7-mechanism/results.md) | RQ7 静态、下游及热身梯度诊断 | 待启动 / 6 | 已完成 | 三项诊断的统计表及实测耗时已汇总 |

### LESS-LoRA v0 动态在线选择批次（RQ10）

| 批次 | 工作 | 状态 | 实际指标 | 结果文件路径 |
| :--- | :--- | :---: | :--- | :--- |
| `less-lora-v0-dynamic/rq10` | RQ10 朴素在线动态梯度选择（8 变体 × 32 任务 × 3 种子，双节点评测） | 运行中（tmux rq10） | 暂无正式结果 | [实际结果](exp/less-lora-v0-dynamic/rq10/results.md) / `outputs/less-lora-v0-dynamic/` |


## GBDS1225 补充队列

| 批次 | 对应问题 | 状态 | 产物 |
| --- | --- | --- | --- |
| [gbds1225-rq2-1/chronos-standard-matched-controls-v1](exp/gbds1225-rq2-1/chronos-standard-matched-controls-v1/results.md) | Q2.1-6 标准起点补足 D10 和 point500 Top | 已入队，等待 P0 | `outputs/gbds1225/gbds1225-rq2-1/chronos-standard-matched-controls-v1` |
| [gbds1225-rq2-2/chronos-one-step-v1](exp/gbds1225-rq2-2/chronos-one-step-v1/results.md) | Q2.2 同权重单步拆分与漂移 | 已入队，单步公式冒烟通过 | `outputs/gbds1225/gbds1225-rq2-2/chronos-one-step-v1` |
| [gbds1225-rq3/chronos-temporal-reference-score-v1](exp/gbds1225-rq3/chronos-temporal-reference-score-v1/results.md) | Q3.2/Q3.3 历史及奇偶折梯度重放 | 已入队，32 项索引校验通过 | `outputs/gbds1225/gbds1225-rq3/chronos-temporal-reference-score-v1` |
| [gbds1225-rq3-2/chronos-reference-density-v1](exp/gbds1225-rq3-2/chronos-reference-density-v1/results.md) | Q3.2 历史三段与密度微调 | 已入队 | `outputs/gbds1225/gbds1225-rq3-2/chronos-reference-density-v1` |
| [gbds1225-rq3-3/chronos-fold-training-v1](exp/gbds1225-rq3-3/chronos-fold-training-v1/results.md) | Q3.3 六个选集的固定预算训练 | 已入队 | `outputs/gbds1225/gbds1225-rq3-3/chronos-fold-training-v1` |
| [gbds1225-rq3-3/chronos-fold-contrast-v1](exp/gbds1225-rq3-3/chronos-fold-contrast-v1/results.md) | Q3.3 奇偶折同折、跨折与随机评估 | 已入队 | `outputs/gbds1225/gbds1225-rq3-3/chronos-fold-contrast-v1` |
| [gbds1225-queue/chronos-mechanism-report-v1](exp/gbds1225-queue/chronos-mechanism-report-v1/results.md) | P2 统一对照汇总 | 已入队 | `outputs/gbds1225/gbds1225-queue/chronos-mechanism-report-v1` |
| [gbds1225-t1/moirai-history-1000-v1](exp/gbds1225-t1/moirai-history-1000-v1/results.md) | T1 Moirai 历史 1,000 步稳定性复核 | 20 个训练单元已入队，等待 Chronos | `outputs/gbds1225/gbds1225-t1/moirai-history-1000-v1` |
| [gbds1225-queue/moirai-t1-validation-v1](exp/gbds1225-queue/moirai-t1-validation-v1/results.md) | Moirai 历史确认依赖队列 | 队列已启动，等待前置 | `outputs/gbds1225/gbds1225-queue/moirai-t1-validation-v1` |
| [gbds1225-rq1-1/chronos-metadata-selection-v1](exp/gbds1225-rq1-1/chronos-metadata-selection-v1/results.md) | P3 元数据与四库均衡选集 | 选集完成 | `outputs/gbds1225/gbds1225-rq1-1/chronos-metadata-selection-v1` |
| [gbds1225-rq1-1/chronos-metadata-training-v1](exp/gbds1225-rq1-1/chronos-metadata-training-v1/results.md) | P3 元数据与四库均衡训练 | 已入队，等待主线前置 | `outputs/gbds1225/gbds1225-rq1-1/chronos-metadata-training-v1` |
| [gbds1225-rq1-2/chronos-rr-cos-score-v1](exp/gbds1225-rq1-2/chronos-rr-cos-score-v1/results.md) | P3 RR-Cos 两点余弦打分 | 已入队，选择冒烟通过 | `outputs/gbds1225/gbds1225-rq1-2/chronos-rr-cos-score-v1` |
| [gbds1225-rq1-2/chronos-rr-cos-training-v1](exp/gbds1225-rq1-2/chronos-rr-cos-training-v1/results.md) | P3 RR-Cos 的 slct 与 union | 已入队 | `outputs/gbds1225/gbds1225-rq1-2/chronos-rr-cos-training-v1` |
| [gbds1225-queue/chronos-main-table-extension-v1](exp/gbds1225-queue/chronos-main-table-extension-v1/results.md) | P3 元数据和 RR-Cos 依赖队列 | 队列已启动，等待前置 | `outputs/gbds1225/gbds1225-queue/chronos-main-table-extension-v1` |
| [gbds1225-t3/chronos-projected-influence-small-v1](exp/gbds1225-t3/chronos-projected-influence-small-v1/results.md) | T3 相对影响函数 20k 小池 | 已入队，闭式逆矩阵对照通过 | `outputs/gbds1225/gbds1225-t3/chronos-projected-influence-small-v1` |
| [gbds1225-rq1-1/chronos-selection-features-v1](exp/gbds1225-rq1-1/chronos-selection-features-v1/results.md) | Q1.1-8 现有选集特征初审 | 已完成阶段统计 | `outputs/gbds1225/gbds1225-rq1-1/chronos-selection-features-v1` |
| [gbds1225-t3/chronos-loss-guided-small-v1](exp/gbds1225-t3/chronos-loss-guided-small-v1/results.md) | T3 零样本原生损失区间 | 试验待队列 | `outputs/gbds1225/gbds1225-t3/chronos-loss-guided-small-v1` |
| [gbds1225-t3/chronos-rds-plus-small-v1](exp/gbds1225-t3/chronos-rds-plus-small-v1/results.md) | T3 加权末层表示 | 试验待队列 | `outputs/gbds1225/gbds1225-t3/chronos-rds-plus-small-v1` |
| [gbds1225-t3/chronos-ts-attr-small-v1](exp/gbds1225-t3/chronos-ts-attr-small-v1/results.md) | T3 时序属性邻域 | 试验待队列 | `outputs/gbds1225/gbds1225-t3/chronos-ts-attr-small-v1` |
| [gbds1225-t3/chronos-lp-mirror-small-v1](exp/gbds1225-t3/chronos-lp-mirror-small-v1/results.md) | T3 线性代理损失差 | 试验待队列 | `outputs/gbds1225/gbds1225-t3/chronos-lp-mirror-small-v1` |
| [gbds1225-queue/chronos-external-methods-v1](exp/gbds1225-queue/chronos-external-methods-v1/results.md) | P3 五项外部方法及终审 | 待 T3 确认 | `outputs/gbds1225/gbds1225-queue/chronos-external-methods-v1` |
| [gbds1225-queue/moirai-main-table-core-v1](exp/gbds1225-queue/moirai-main-table-core-v1/results.md) | P4 Moirai 独立主表队列 | 队列等待前置 | `outputs/gbds1225/gbds1225-queue/moirai-main-table-core-v1` |
