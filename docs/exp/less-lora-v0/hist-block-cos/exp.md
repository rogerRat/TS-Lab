# less-lora-v0/hist-block-cos

## 问题与假设

检验 RQ3 发现的单窗梯度噪声能否通过双侧聚合减弱，并转化为纯外部训练或联合训练的预测增益。

| 基准块大小 | 训练标识 | 每种方式规模 | 状态 |
| --- | --- | --- | --- |
| 16 | `s1-slct-hist-block-cos-b16`、`s1-union-hist-block-cos-b16` | 各 32 任务 × 3 种子 | 已完成 |
| 32 | `s1-slct-hist-block-cos-b32`、`s1-union-hist-block-cos-b32` | 各 32 任务 × 3 种子 | 已完成 |

## 聚合和选数

- 参考侧按检查点取完整安全历史的 FP32 SGD 投影算术均值，再做 L2 单位化。
- 候选侧按轨迹与时间排序。M 窗轨迹切为 `max(1, floor(M/B))` 个连续互斥的 `array_split` 块。保留短轨迹和全部现有候选窗。使用符号对齐后的 FP32 Adam 更新投影算术均值，再做 L2 单位化。零范数候选块在该检查点记 0 分。
- 每检查点的块分数为该块与参考均值的余弦乘以 `sqrt(M_b / (M_b+B))`。分别在 ckpt-100 与 ckpt-500 计算后等权平均。块分数并列按块内最小原候选行号。按降序选块，末块按时间顺序截断，严格保留 14,305 窗。每任务和 B 共用选集供两个训练方式和三个种子使用。
- 复用梯度缓存 `outputs/less-lora/s01-grad-cache/` 和 `outputs/less-lora-v0/s01-grad-cache/`。投影为 4,096 维 FP32 CountSketch，投影种子 0。

归一化顺序。两个检查点均先在参考侧使用完整安全历史和候选侧使用块内窗口，对保留原幅值的投影做均值，再对两个均值向量做 L2 单位化。在同一检查点计算余弦和收缩系数后，才对两个检查点的分数标量取等权均值。

## 训练与评测

共 384 个新增单元。纯外部训练仅用选集，联合训练加入完整安全历史。复用同训练方式的随机组和阶段 1 的四个安全历史单窗组（Linear-Cos、Linear-Dot、RR-Cos、RR-Dot），按任务、种子配对。模型、切分、LoRA、种子、优化器、步数、GPU 并行口径和完整 Test 评测沿用 [全跨度等量历史配置](../hist-uniform-n/exp.md#冻结训练与评测)。MASE、WQL 沿用阶段 1/2 的任务级配对相对差均值、95% Bootstrap 区间及胜、平、负计数。

## 执行与产物

- 配置 `configs/exp/less-lora/followups.json`。
- 队列作业 2，命令 `bash scripts/exp/less-lora/launch.sh followup hist-block-cos`，排在全跨度历史之后。获得主批次锁并验证主批次 `.complete` 后运行。
- 结果 `outputs/less-lora-v0/followups/hist-block-cos/paired.json`，同目录保留选数清单、运行合同、逐单元指标和 `.complete`。
- 日志 `logs/less-lora-v0/hist-block-cos/`，队列日志 `logs/less-lora-v0/followup-queue/2/`。

文档创建及最后记录时间 2026-12-09T14:34:54+08:00。实际启动时间 2026-12-09T18:13:05+08:00。

实际完成时间 2026-12-09T21:10:37+08:00。最后更新 2026-12-10T00:17:16+08:00。
