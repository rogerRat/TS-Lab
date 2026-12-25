# 参考目标分开后还有多少收益

## 当时要回答的问题
测试目标不再与选数所用预测标签重合时，原测试参考选数的收益能保留多少？调低选数预算能否改善对侧评估？

## 实际测试与结果
按原测试顺序零基奇偶分两折，原 10% 和追加的 2% 分别用 A 选数只评 B、用 B 选数只评 A，按原行序合并预测。各预算 32 任务 × 3 种子、每配对两次训练。相对历史 RR，完整测试 RR 的误差为 −4.12% / −3.82%，10% 交叉为 +1.14% / +1.98%，后者逐任务胜 16 / 13 项。2% 交叉较 10% 交叉为 +0.692% / +1.397%，三个种子的两项均值都升高。

## 解读与边界
10% 交叉的任务等权平均优势没有保留。参考标签分开也伴随每折参考量减少，两折仍处于同一测试期，输入上下文可重叠。窗口数与序列偏移复核是事后切片。至少 64 窗的 18 项对历史 RR 仍只有 9 / 6 胜，水平、趋势、季节偏移与 MASE 收益的 Spearman ρ 分别为 −0.21、−0.08、−0.15。2% 的交叉结果使用测试折监督，和安全历史的 1% 联合配置有不同训练池和参考边界。

- [梯度空间的任务级复核](../gradient-alignment/results.md)

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `tst-absplit-slct` | 分离选数所用测试标签和评测目标后，10% 测试参考还保留多少收益？ | 96 组配对、192 次微调。相对历史 RR 为 +1.14% MASE、+1.98% WQL。 | [设计](../../../lead-method-search/tst-absplit-slct/exp.md) · [结果](../../../lead-method-search/tst-absplit-slct/results.md) · [原始结果](../../../../../outputs/lead-method-search/tst-absplit-slct/by_seed.csv) |
| `lead-method-search` | `route-a-cross02-seed-0` | 将对侧评测的外部预算从 10% 降到 2%，能否改善跨折迁移？ | 32/32，MASE +0.771%，WQL +1.317%。 | [设计](../../../lead-method-search/route-a-cross02-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-cross02-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-cross02/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-cross02-seed-1` | 将对侧评测的外部预算从 10% 降到 2%，能否改善跨折迁移？ | 32/32，MASE +0.651%，WQL +1.462%。 | [设计](../../../lead-method-search/route-a-cross02-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-cross02-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-cross02/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-cross02-seed-2` | 将对侧评测的外部预算从 10% 降到 2%，能否改善跨折迁移？ | 32/32，MASE +0.654%，WQL +1.411%。 | [设计](../../../lead-method-search/route-a-cross02-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-cross02-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-cross02/seed-2/by_task.csv) |
<!-- EVIDENCE END -->
