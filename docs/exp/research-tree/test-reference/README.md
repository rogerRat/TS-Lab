# 真实测试参考的优势怎样解释

实验 01 在固定选数、训练预算时观察到，同一测试池提供参考梯度和评测目标的 RR 选数相对历史 RR，平均误差下降 4.12% MASE、3.82% WQL。后续分别改评分函数、分离实际评测目标，并检查投影梯度空间。使用测试目标的批次作为诊断，安全历史方案见[历史选数分支](../historical-selection/README.md)。

- [梯度符号](score-sign/results.md) · 绝对内积替换带符号评分后，大部分任务退化。
- [目标分离](target-separation/results.md) · A/B 对侧评估下，完整测试方法的平均优势没有保留。
- [梯度与选集](gradient-alignment/results.md) · 余弦差与任务级收益同向，整体跨折优势有限。

## 实验与批次

| 实验代号 | 批次代号 | 问题 | 结论 | 证据 |
| --- | --- | --- | --- | --- |
| `lead-v0-gradient-alignment` | `lead-v0-gradient-alignment` | 固定训练预算下，历史梯度选数、RR / Linear 和合入安全历史各有什么作用？ | 1,184 条去重结果。refT+hist-slct（RR）MASE / WQL 平均排名 6.63 / 6.47。 | [结果](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/results.md) |
| `lead-method-search` | `tst-slct-abs` | 固定 10% 测试参考的外部训练池，去掉梯度内积符号会怎样？ | 96/96。胜有符号测试 RR 的任务数为 MASE 2、WQL 3。 | [结果](../../lead-method-search/tst-slct-abs/results.md) |
| `lead-method-search` | `tst-absplit-slct` | 分离选数所用测试标签和评测目标后，10% 测试参考还保留多少收益？ | 96 组配对、192 次微调。相对历史 RR 为 +1.14% MASE、+1.98% WQL。 | [结果](../../lead-method-search/tst-absplit-slct/results.md) |
| `lead-method-search` | `tst-absplit-grad-align` | 跨折梯度余弦及选集重合度能解释交叉微调的任务差异吗？ | 32/32。余弦差中位数 −0.0723，11/32 项为正。 | [结果](../../lead-method-search/tst-absplit-grad-align/results.md) |
