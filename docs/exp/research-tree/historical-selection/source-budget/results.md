# 外部候选保留多少

## 当时要回答的问题
固定 1,000 步、32,000 次训练窗口曝光时，取更短的历史 RR 前缀能否改善纯源或历史联合训练？

## 实际测试与结果
32 项任务、三种子。1%、2%、5% 的外部池分别含 14,305、28,610、71,526 行，对照为同任务、同种子的原 10% 池。相对百分比为任务和种子配对后的等权平均。

| 预算 | 外部单池 MASE / WQL | 均匀历史联合 MASE / WQL |
| --- | ---: | ---: |
| 1% | −0.360% / +0.031% | **−1.384% / −1.304%** |
| 2% | −0.050% / +0.291% | −0.804% / −0.781% |
| 5% | −0.257% / −0.080% | −0.094% / −0.010% |

1% 联合配置两个指标各有 24/32 项改善。三个种子两项指标均值都下降。

## P0：同规模随机与 1% 以下扫描

| 外部池 | 相对 10% RR 均匀联合的 MASE / WQL | 实际历史曝光中位数 |
| --- | --- | --- |
| 10% RR | +0.000% / +0.000% | 1.147% |
| 1% RR | −1.384% / −1.304% | 10.372% |
| 1% random | −1.171% / −0.969% | 10.372% |
| 0.5% RR | −0.998% / −0.673% | 18.661% |
| 0.2% RR | −0.768% / +0.225% | 36.097% |
| 0.1% RR | −0.481% / −0.151% | 53.091% |

32 项任务、三个种子。1% RR 与 1% random 的安全历史窗及实际历史抽样数逐任务逐种子相同。同规模直接配对差为 −0.198% MASE / −0.314% WQL，95% 任务自举区间分别为 [−0.914%, +0.563%] / [−1.102%, +0.531%]。随机池复现了相对原 10% RR 联合基线的大部分平均改善。

三个亚 1% RR 点相对 1% 的两项均值均升高；相邻比例配对区间均跨零。本任务集上 1% 是试过的均匀联合配置中平均误差最低的比例，精确拐点和跨集合表现仍缺乏证据。表中曝光中位数按 32 项任务 × 3 种子的实际抽样记录计算。

## 解读与边界
缩短前缀也提高了均匀合池中历史窗口被抽到的概率。纯外部池的改变更小，P0 补充同规模随机对照和固定曝光比较。候选比例由种子 0 在相同任务集上选择，种子 1、2 检验训练随机性。

- [历史曝光的直接对照](../history-exposure/results.md)
- [同预算选集质量与去重重训](../selection-quality/results.md)
- [三种子配对和重点任务](../../../lead-method-search/route-a-analysis.md)

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `route-a-alpha01-hist-seed-0` | 将 RR 外部单池的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.568%，WQL -0.045%。 | [设计](../../../lead-method-search/route-a-alpha01-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha01-union-seed-0` | 将 RR 历史联合的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -1.401%，WQL -1.259%。 | [设计](../../../lead-method-search/route-a-alpha01-union-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-union-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-union/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-hist-seed-0` | 将 RR 外部单池的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.618%，WQL -0.194%。 | [设计](../../../lead-method-search/route-a-alpha02-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-union-seed-0` | 将 RR 历史联合的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.410%，WQL -0.879%。 | [设计](../../../lead-method-search/route-a-alpha02-union-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-union-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-union/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-hist-seed-0` | 将 RR 外部单池的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.080%，WQL +0.188%。 | [设计](../../../lead-method-search/route-a-alpha05-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-union-seed-0` | 将 RR 历史联合的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.076%，WQL -0.287%。 | [设计](../../../lead-method-search/route-a-alpha05-union-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-union-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-union/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-alpha01-hist-seed-1` | 将 RR 外部单池的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.367%，WQL +0.063%。 | [设计](../../../lead-method-search/route-a-alpha01-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha01-union-seed-1` | 将 RR 历史联合的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -1.467%，WQL -1.166%。 | [设计](../../../lead-method-search/route-a-alpha01-union-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-union-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-union/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-hist-seed-1` | 将 RR 外部单池的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE +0.009%，WQL +0.293%。 | [设计](../../../lead-method-search/route-a-alpha02-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-union-seed-1` | 将 RR 历史联合的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.990%，WQL -0.851%。 | [设计](../../../lead-method-search/route-a-alpha02-union-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-union-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-union/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-hist-seed-1` | 将 RR 外部单池的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.642%，WQL -0.386%。 | [设计](../../../lead-method-search/route-a-alpha05-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-union-seed-1` | 将 RR 历史联合的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE +0.024%，WQL +0.248%。 | [设计](../../../lead-method-search/route-a-alpha05-union-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-union-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-union/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-alpha01-hist-seed-2` | 将 RR 外部单池的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.146%，WQL +0.075%。 | [设计](../../../lead-method-search/route-a-alpha01-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-alpha01-union-seed-2` | 将 RR 历史联合的外部比例降到 1%，相比同口径 10% 池能否降误差？ | 32/32，MASE -1.283%，WQL -1.487%。 | [设计](../../../lead-method-search/route-a-alpha01-union-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha01-union-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha01-union/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-hist-seed-2` | 将 RR 外部单池的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE +0.460%，WQL +0.775%。 | [设计](../../../lead-method-search/route-a-alpha02-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-alpha02-union-seed-2` | 将 RR 历史联合的外部比例降到 2%，相比同口径 10% 池能否降误差？ | 32/32，MASE -1.011%，WQL -0.614%。 | [设计](../../../lead-method-search/route-a-alpha02-union-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha02-union-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha02-union/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-hist-seed-2` | 将 RR 外部单池的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.048%，WQL -0.042%。 | [设计](../../../lead-method-search/route-a-alpha05-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-alpha05-union-seed-2` | 将 RR 历史联合的外部比例降到 5%，相比同口径 10% 池能否降误差？ | 32/32，MASE -0.229%，WQL +0.007%。 | [设计](../../../lead-method-search/route-a-alpha05-union-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-alpha05-union-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-alpha05-union/seed-2/by_task.csv) |
| `lead-method-search` | `p0-union-controls` | 同规模 RR 能否胜随机，1% 以下是否继续改善，固定 10% 外部池提高历史曝光能否复现收益？ | 480/480。1% RR 对 1% random 为 −0.198% / −0.314%，区间均跨零；亚 1% 各点均值高于 1%；10% RR 固定 9.375% 历史为 +0.024% / +0.560%。 | [结果](../../../lead-method-search/p0-union-controls/results.md) |
<!-- EVIDENCE END -->
