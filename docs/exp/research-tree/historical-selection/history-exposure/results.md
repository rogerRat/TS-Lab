# 历史窗口应看到多少次

## 当时要回答的问题
缩小外部选集时，收益能否由历史曝光增加解释？固定历史抽样比例时，历史 RR 选池与随机外部池怎样比较？

## 实际测试与结果
按种子 0 训练记录，原 10% 联合池与 1% 联合池的实际历史抽样比例中位数分别为 1.184%、10.386%。正式比较固定每批 3、8、16 个历史窗口，分别对应实际 9.375%、25%、50%。同种子的 10% 随机外部池复用实验 01 产物。

| 配置 | 对原 10% 均匀联合的 MASE / WQL |
| --- | ---: |
| 固定 3/32，1% RR | −0.531% / +0.098% |
| 固定 8/32，1% RR | −1.135% / −0.339% |
| 固定 16/32，1% RR | −0.464% / +0.514% |
| 固定 8/32，10% 随机 | −0.802% / +0.264% |

按直接配对，固定 25% 的 1% RR 相对 1% 均匀联合为 +0.251% / +0.980%，相对固定 25% 的 10% 随机为 −0.259% / −0.459%。

## P0：保持外部池时提高历史曝光

保持原 10% RR 外部池，仅将训练改为每批固定 3 个历史窗（9.375%），相对同池均匀联合为 +0.024% MASE / +0.560% WQL，两项区间均跨零。在同为 9.375% 历史曝光时，1% RR 相对 10% RR 为 −0.546% / −0.436%，两项区间仍跨零。在同一个 1% RR 池内，固定 9.375% 相对均匀联合反而为 +0.881% / +1.459%，对应区间 [+0.020%, +1.891%] / [+0.421%, +2.635%]。固定配比也改变了不同任务间的曝光分布和批内组成，因而这些结果只针对本次采样方案。

- [同规模随机与亚 1% 扫描](../source-budget/results.md)

## P0：按安全历史窗数分桶

有放回均匀联合的名义历史份额为 $N_{\mathrm{ref}}/(N_{\mathrm{ref}}+14{,}305)$。三种子平均的实际历史曝光与理论值最多相差 0.281 个百分点，与固定 9.375% 的交点约为 1,480 个历史窗。

| 历史窗数 | 任务数 | 均匀组实际历史曝光 | MASE 相对变化（95% 区间） | WQL 相对变化（95% 区间） |
| --- | ---: | ---: | ---: | ---: |
| <740 | 9 | 1.90% | −0.861% [−3.595%, +1.258%] | −1.788% [−4.655%, +0.696%] |
| 740–1,479 | 6 | 5.35% | +0.348% [−1.772%, +2.801%] | +0.061% [−1.858%, +2.358%] |
| 1,480–2,959 | 5 | 13.20% | −0.615% [−1.358%, +0.061%] | −0.328% [−0.623%, −0.009%] |
| ≥2,960 | 12 | 35.90% | −1.313% [−2.102%, −0.565%] | −2.009% [−3.544%, −0.702%] |

负值表示均匀联合误差更低。历史窗最多的分桶里，均匀联合的历史份额为 35.90%，两项误差均改善。历史窗较少时区间更宽，分桶结果仍不足以确定单调关系或每个任务的最优权重。 [分桶图](../../../../../outputs/lead-method-search/p0-gradient-weight-audit/weight_bins.png) · [逐任务统计](../../../../../outputs/lead-method-search/p0-gradient-weight-audit/weight_by_task.csv)

## 解读与边界
固定 25% 是已试三档里表现最好的配置，均匀联合的任务内历史份额会随历史窗数变化。路线 A 的 25% 对照只固定曝光，池大小仍有差异。P0 另行补齐同规模随机对照和原 10% RR 提权对照。固定配比的结果还取决于各任务原本可用的历史窗数量。

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `route-a-diagnostics` | 历史实际抽样曝光与两个测试折的诊断差异是什么？ | 32/32，零训练。原 10% 联合池的历史实际抽样份额中位数为 1.184%。 | [设计](../../../lead-method-search/route-a-diagnostics/exp.md) · [结果](../../../lead-method-search/route-a-diagnostics/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-diagnostics/by_task.csv) |
| `lead-method-search` | `route-a-mix10-hist-seed-0` | 保留 1% RR，固定历史曝光 9.375% 后表现如何？ | 32/32，MASE -0.597%，WQL -0.469%。 | [设计](../../../lead-method-search/route-a-mix10-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-mix10-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix10-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-mix25-hist-seed-0` | 保留 1% RR，固定历史曝光 25% 后表现如何？ | 32/32，MASE -1.297%，WQL -0.675%。 | [设计](../../../lead-method-search/route-a-mix25-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-mix25-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix25-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-mix50-hist-seed-0` | 保留 1% RR，固定历史曝光 50% 后表现如何？ | 32/32，MASE -0.486%，WQL +0.154%。 | [设计](../../../lead-method-search/route-a-mix50-hist-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-mix50-hist-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix50-hist/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-mix-rand10-seed-0` | 同为 25% 固定历史曝光，10% 随机池与 1% RR 池的结果如何？ | 32/32，MASE -0.885%，WQL -0.220%。 | [设计](../../../lead-method-search/route-a-mix-rand10-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-mix-rand10-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix-rand10/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-mix10-hist-seed-1` | 保留 1% RR，固定历史曝光 9.375% 后表现如何？ | 32/32，MASE -0.525%，WQL +0.247%。 | [设计](../../../lead-method-search/route-a-mix10-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-mix10-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix10-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-mix25-hist-seed-1` | 保留 1% RR，固定历史曝光 25% 后表现如何？ | 32/32，MASE -0.839%，WQL -0.083%。 | [设计](../../../lead-method-search/route-a-mix25-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-mix25-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix25-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-mix50-hist-seed-1` | 保留 1% RR，固定历史曝光 50% 后表现如何？ | 32/32，MASE -0.099%，WQL +0.808%。 | [设计](../../../lead-method-search/route-a-mix50-hist-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-mix50-hist-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix50-hist/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-mix-rand10-seed-1` | 同为 25% 固定历史曝光，10% 随机池与 1% RR 池的结果如何？ | 32/32，MASE -1.054%，WQL -0.411%。 | [设计](../../../lead-method-search/route-a-mix-rand10-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-mix-rand10-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix-rand10/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-mix10-hist-seed-2` | 保留 1% RR，固定历史曝光 9.375% 后表现如何？ | 32/32，MASE -0.472%，WQL +0.516%。 | [设计](../../../lead-method-search/route-a-mix10-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-mix10-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix10-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-mix25-hist-seed-2` | 保留 1% RR，固定历史曝光 25% 后表现如何？ | 32/32，MASE -1.268%，WQL -0.259%。 | [设计](../../../lead-method-search/route-a-mix25-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-mix25-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix25-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-mix50-hist-seed-2` | 保留 1% RR，固定历史曝光 50% 后表现如何？ | 32/32，MASE -0.807%，WQL +0.579%。 | [设计](../../../lead-method-search/route-a-mix50-hist-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-mix50-hist-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix50-hist/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-mix-rand10-seed-2` | 同为 25% 固定历史曝光，10% 随机池与 1% RR 池的结果如何？ | 32/32，MASE -0.466%，WQL +1.421%。 | [设计](../../../lead-method-search/route-a-mix-rand10-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-mix-rand10-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-mix-rand10/seed-2/by_task.csv) |
| `lead-method-search` | `p0-union-controls` | 同规模 RR 能否胜随机，1% 以下是否继续改善，固定 10% 外部池提高历史曝光能否复现收益？ | 480/480。1% RR 对 1% random 为 −0.198% / −0.314%，区间均跨零；亚 1% 各点均值高于 1%；10% RR 固定 9.375% 历史为 +0.024% / +0.560%。 | [结果](../../../lead-method-search/p0-union-controls/results.md) |
| `lead-method-search` | `p0-gradient-weight-audit` | NMS-RR 是否富集低范数窗，历史窗数怎样改变均匀联合的曝光和效果？ | CPU 零训练。NMS-RR / random 原始范数 P50 为 112.26 / 81.12。历史窗 ≥2,960 的 12 项任务中，均匀联合相对固定配比为 −1.313% / −2.009%。 | [设计](../../../lead-method-search/p0-gradient-weight-audit/exp.md) · [结果](../../../lead-method-search/p0-gradient-weight-audit/results.md) |
<!-- EVIDENCE END -->
