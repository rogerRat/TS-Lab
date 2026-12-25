# 参考专家怎样组织

## 当时要回答的问题
RR 的逐窗参考可能产生波动。先按方向聚类或按时间合并相邻梯度，再让代表专家轮选，能否在相同预算下改善后训练？

## 实际测试与结果
在相同 1% 外部预算和均匀联合采样下比较 8/16 个归一化 K-means 质心、4/8 窗连续时间块。各配置训练三种子。

| 专家 | 相对原 10% 联合 MASE / WQL |
| --- | ---: |
| 8 簇 | −0.297% / −0.006% |
| 16 簇 | −0.536% / −0.206% |
| 4 窗块 | −0.842% / −0.908% |
| 8 窗块 | −1.179% / −0.983% |

8 窗块是四种专家中表现最好的配置。相对同预算的原始逐窗 RR，直接配对为 +0.227% / +0.363%。

## 解读与边界
四种聚合没有超过匹配预算与采样规则的原始 RR。当前设置同时改变了参考数量、方向和票数分布，结果难以把落差归结为某一种梯度噪声。

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `route-a-expert-km08-seed-0` | 用8 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE +0.121%，WQL +0.167%。 | [设计](../../../lead-method-search/route-a-expert-km08-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-expert-km08-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km08/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-expert-km16-seed-0` | 用16 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.205%，WQL +0.060%。 | [设计](../../../lead-method-search/route-a-expert-km16-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-expert-km16-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km16/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-expert-block04-seed-0` | 用每 4 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.367%，WQL -0.361%。 | [设计](../../../lead-method-search/route-a-expert-block04-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-expert-block04-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block04/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-expert-block08-seed-0` | 用每 8 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.982%，WQL -0.929%。 | [设计](../../../lead-method-search/route-a-expert-block08-seed-0/exp.md) · [结果](../../../lead-method-search/route-a-expert-block08-seed-0/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block08/seed-0/by_task.csv) |
| `lead-method-search` | `route-a-expert-km08-seed-1` | 用8 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.471%，WQL +0.034%。 | [设计](../../../lead-method-search/route-a-expert-km08-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-expert-km08-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km08/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-expert-km16-seed-1` | 用16 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.808%，WQL -0.543%。 | [设计](../../../lead-method-search/route-a-expert-km16-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-expert-km16-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km16/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-expert-block04-seed-1` | 用每 4 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.944%，WQL -1.117%。 | [设计](../../../lead-method-search/route-a-expert-block04-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-expert-block04-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block04/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-expert-block08-seed-1` | 用每 8 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -1.521%，WQL -1.162%。 | [设计](../../../lead-method-search/route-a-expert-block08-seed-1/exp.md) · [结果](../../../lead-method-search/route-a-expert-block08-seed-1/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block08/seed-1/by_task.csv) |
| `lead-method-search` | `route-a-expert-km08-seed-2` | 用8 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.543%，WQL -0.219%。 | [设计](../../../lead-method-search/route-a-expert-km08-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-expert-km08-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km08/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-expert-km16-seed-2` | 用16 个 K-means 质心作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -0.597%，WQL -0.134%。 | [设计](../../../lead-method-search/route-a-expert-km16-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-expert-km16-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-km16/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-expert-block04-seed-2` | 用每 4 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -1.215%，WQL -1.247%。 | [设计](../../../lead-method-search/route-a-expert-block04-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-expert-block04-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block04/seed-2/by_task.csv) |
| `lead-method-search` | `route-a-expert-block08-seed-2` | 用每 8 窗聚合的时间块作参考专家，能否改善 1% 逐窗 RR 联合训练？ | 32/32，MASE -1.033%，WQL -0.858%。 | [设计](../../../lead-method-search/route-a-expert-block08-seed-2/exp.md) · [结果](../../../lead-method-search/route-a-expert-block08-seed-2/results.md) · [原始结果](../../../../../outputs/lead-method-search/route-a/route-a-expert-block08/seed-2/by_task.csv) |
<!-- EVIDENCE END -->
