# 路线 A 跨批结果

[共享协议](route-a-protocol.md)。

### 路线 A 三种子复核（2026-12-07）

**主方法保留 1% 历史 RR 选集与 refT 均匀拼池。** 32 任务 × 3 种子的等权平均相对变化为 MASE −1.384%、WQL −1.304%，对照为同任务同种子的原 10% 联合池。三个种子两项误差均下降。先在每项任务内平均三个种子的相对变化，两项指标各有 24/32 项任务改善。比例是探索集上选定的，重复种子复核训练随机性，任务集合保持相同。

| 比较（逐任务逐种子配对，负值表示误差降低） | MASE | WQL |
| --- | ---: | ---: |
| 1% 均匀联合池 vs 10% 均匀联合池 | −1.384% | −1.304% |
| 2% 均匀联合池 vs 10% 均匀联合池 | −0.804% | −0.781% |
| 5% 均匀联合池 vs 10% 均匀联合池 | −0.094% | −0.010% |
| 1% 外部单池 vs 10% 外部单池 | −0.360% | +0.031% |
| 1% RR + 固定 25% 历史 vs 1% RR 均匀联合池 | +0.251% | +0.980% |
| 1% RR vs 10% 随机外部池，固定同为 25% 历史 | −0.259% | −0.459% |
| 8 窗块专家 vs 原始 RR，同为 1% 均匀联合池 | +0.227% | +0.363% |
| 2% A/B 交叉 vs 10% A/B 交叉 | +0.692% | +1.397% |

- **选数与历史曝光。** 种子 0 中，历史实际抽样份额的任务中位数从 10% 外部池的 1.184% 上升到 1% 外部池的 10.386%。缩池同时减少外部尾部和增加历史曝光，联合池结果无法独立估算两者贡献。外部单池的收益明显更小。
- **固定配比与随机对照。** 25% 是三档固定配比中表现最好的，每个种子均逊于 1% 均匀联合池。与同配比随机对照相比，RR 在种子 0、2 改善，在种子 1 退化。两组外部池预算分别为 1% 与 10%，该比较无法单独估计梯度选数的因果贡献。
- **去噪专家。** 8 窗块是四种专家中的最优平均配置，相对原 10% 联合池为 MASE −1.179%、WQL −0.983%，同预算、同联合抽样下仍弱于原始 RR。聚类中心的平均指标也弱于 8 窗块。2% A/B 交叉在三个种子上均弱于原 10% A/B 交叉。
- **重点任务。** 1% 联合池相对原 10% 联合池的 MASE / WQL 变化为 EPF-FR −5.85% / −4.67%，EPF-PJM +0.47% / +1.19%，Coastal_T_S/20T −5.27% / −1.90%，ENTSO-E 15T −1.09% / −3.04%、30T −6.63% / −8.29%、1H −0.63% / −0.88%。固定 25% 相对 1% 均匀联合在 EPF-FR 改善 8.27% / 8.24%，在 EPF-PJM 退化 7.73% / 8.24%。

队列于 10:39（北京时间）正常退出。核对 45 个正式批次、1,440 个唯一评估单元、1,536 次训练、全部完成标记与保存的权重文件。计算使用 `outputs/lead-method-search/route-a/results_available.csv`、实际抽样训练记录和各种子的 `selected_vs_random.csv`。先对每个任务和种子计算相对变化，再对 96 个配对等权平均。逐批及逐任务原始指标仍保留原目录。

## 15 个配置的三种子完整对比

对每个配置汇总三个种子的 96 个任务配对。每个配对用新值除以同任务同种子对照，再减 1。外部单池对照为 10% 历史 RR，联合、固定配比和专家以原 10% 联合 RR 为对照，交叉折以原 10% 交叉折为对照。

| 配置 | MASE 变化 | WQL 变化 | 三个种子的批次结果 |
| --- | ---: | ---: | --- |
| route-a-alpha01-hist | -0.360% | +0.031% | [种子 0](route-a-alpha01-hist-seed-0/results.md) / [种子 1](route-a-alpha01-hist-seed-1/results.md) / [种子 2](route-a-alpha01-hist-seed-2/results.md) |
| route-a-alpha01-union | -1.384% | -1.304% | [种子 0](route-a-alpha01-union-seed-0/results.md) / [种子 1](route-a-alpha01-union-seed-1/results.md) / [种子 2](route-a-alpha01-union-seed-2/results.md) |
| route-a-alpha02-hist | -0.050% | +0.291% | [种子 0](route-a-alpha02-hist-seed-0/results.md) / [种子 1](route-a-alpha02-hist-seed-1/results.md) / [种子 2](route-a-alpha02-hist-seed-2/results.md) |
| route-a-alpha02-union | -0.804% | -0.781% | [种子 0](route-a-alpha02-union-seed-0/results.md) / [种子 1](route-a-alpha02-union-seed-1/results.md) / [种子 2](route-a-alpha02-union-seed-2/results.md) |
| route-a-alpha05-hist | -0.257% | -0.080% | [种子 0](route-a-alpha05-hist-seed-0/results.md) / [种子 1](route-a-alpha05-hist-seed-1/results.md) / [种子 2](route-a-alpha05-hist-seed-2/results.md) |
| route-a-alpha05-union | -0.094% | -0.010% | [种子 0](route-a-alpha05-union-seed-0/results.md) / [种子 1](route-a-alpha05-union-seed-1/results.md) / [种子 2](route-a-alpha05-union-seed-2/results.md) |
| route-a-mix10-hist | -0.531% | +0.098% | [种子 0](route-a-mix10-hist-seed-0/results.md) / [种子 1](route-a-mix10-hist-seed-1/results.md) / [种子 2](route-a-mix10-hist-seed-2/results.md) |
| route-a-mix25-hist | -1.135% | -0.339% | [种子 0](route-a-mix25-hist-seed-0/results.md) / [种子 1](route-a-mix25-hist-seed-1/results.md) / [种子 2](route-a-mix25-hist-seed-2/results.md) |
| route-a-mix50-hist | -0.464% | +0.514% | [种子 0](route-a-mix50-hist-seed-0/results.md) / [种子 1](route-a-mix50-hist-seed-1/results.md) / [种子 2](route-a-mix50-hist-seed-2/results.md) |
| route-a-mix-rand10 | -0.802% | +0.264% | [种子 0](route-a-mix-rand10-seed-0/results.md) / [种子 1](route-a-mix-rand10-seed-1/results.md) / [种子 2](route-a-mix-rand10-seed-2/results.md) |
| route-a-expert-km08 | -0.297% | -0.006% | [种子 0](route-a-expert-km08-seed-0/results.md) / [种子 1](route-a-expert-km08-seed-1/results.md) / [种子 2](route-a-expert-km08-seed-2/results.md) |
| route-a-expert-km16 | -0.536% | -0.206% | [种子 0](route-a-expert-km16-seed-0/results.md) / [种子 1](route-a-expert-km16-seed-1/results.md) / [种子 2](route-a-expert-km16-seed-2/results.md) |
| route-a-expert-block04 | -0.842% | -0.908% | [种子 0](route-a-expert-block04-seed-0/results.md) / [种子 1](route-a-expert-block04-seed-1/results.md) / [种子 2](route-a-expert-block04-seed-2/results.md) |
| route-a-expert-block08 | -1.179% | -0.983% | [种子 0](route-a-expert-block08-seed-0/results.md) / [种子 1](route-a-expert-block08-seed-1/results.md) / [种子 2](route-a-expert-block08-seed-2/results.md) |
| route-a-cross02 | +0.692% | +1.397% | [种子 0](route-a-cross02-seed-0/results.md) / [种子 1](route-a-cross02-seed-1/results.md) / [种子 2](route-a-cross02-seed-2/results.md) |
