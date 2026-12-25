# 安全历史选数怎样改善后训练

## 当时的问题和测试

实验 01 在固定 10% 选数预算与正式训练步数下，比较历史 RR、历史 Linear、随机、全源和历史单池，并检查历史与外部窗口联合采样。路线 A 随后把外部池大小、历史曝光和专家构造拆开验证。两项实验沿用 Chronos-2 Small 和冻结的 32 项 TIME/FEV 任务。

## 结果与解释

实验 01 的 1,184 条去重结果中，历史 RR 与相同参考的 Linear 比较，MASE / WQL 分别胜 26 / 27 项。历史与外部 RR 选集联合取得未使用测试目标的设置中的最佳平均排名 6.63 / 6.47，胜 random 23 / 22 项。路线 A 在同一任务组上进一步得到 1% RR 均匀联合相对原 10% 联合池的 −1.384% / −1.304%。

P0 补齐同规模随机和 10% 原池提权。1% random 复现了大部分缩池收益；将原 10% RR 池固定到 9.375% 历史曝光未复现 1% 联合的平均收益。更小的三个 RR 比例均值也未继续改善。

历史窗最多的任务从更高历史曝光中获益。完全去重叠的选集保留了大部分局部余弦优势，配对误差区间仍跨零。原始范数体检未观察到近零梯度富集，四检查点满配压力测试已完成。相对 1% random，MASE −0.391%、WQL −0.457%，两项区间均跨零。

## 边界

实验 01 控制的是后训练步数和抽样次数。选数及梯度计算费用未计入统一总预算。不同来源的部分候选轨迹依赖元数据审计。路线 A 的重复种子保留同一任务组，规模和训练阶段的结论限于冻结协议。GPU 预演验证工程可执行性，正式指标来自完整评估。

- [外部候选保留多少](source-budget/results.md)
- [历史窗口应看到多少次](history-exposure/results.md)
- [参考专家怎样组织](reference-experts/results.md)
- [梯度选数能否拉开同预算随机选集](selection-quality/results.md)
- [路线 A 共享协议与全配置结果](../../lead-method-search/route-a-analysis.md)

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-v0-gradient-alignment` | `lead-v0-gradient-alignment` | 固定训练预算下，历史梯度选数、RR / Linear 和合入安全历史各有什么作用？ | 1,184 条去重结果。refT+hist-slct（RR）MASE / WQL 平均排名 6.63 / 6.47。 | [设计](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/exp.md) · [结果](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/results.md) · [原始结果](../../../../outputs/lead-v0-gradient-alignment/tables/results_by_seed.csv) |
| `lead-method-search` | `route-a-preflight` | 原路线 A 的多种训练、选数与评测配置能否并行跑通？ | 12/12 组，13 次训练；最大评估任务有 6,316 个测试窗。 | [设计](../../lead-method-search/route-a-preflight/exp.md) · [结果](../../lead-method-search/route-a-preflight/results.md) · [原始结果](../../../../outputs/lead-method-search/route-a/route-a-preflight/summary.json) |
| `lead-method-search` | `p0-union-controls` | 同规模 RR 能否胜随机，1% 以下是否继续改善，固定 10% 外部池提高历史曝光能否复现收益？ | 480/480。1% RR 对 1% random 为 −0.198% / −0.314%，区间均跨零；亚 1% 各点均值高于 1%；10% RR 固定 9.375% 历史为 +0.024% / +0.560%。 | [结果](../../lead-method-search/p0-union-controls/results.md) |
<!-- EVIDENCE END -->
