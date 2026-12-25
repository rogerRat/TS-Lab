# lead-method-search/p0-temporal-nms-rr 实验设计

2026-12-07 创建（北京时间）。运行时间与进度见 [批次结果](results.md)。

复核 [P0 同预算训练对照](../p0-union-controls/exp.md) 与 [余弦和切片诊断](../p0-rr-cosine-overlap/results.md)。目标是量化移除同轨迹重叠切片后，局部梯度对齐、源轨迹覆盖和均匀联合训练误差的变化。

| 方法 | 每任务外部池 | 历史窗与训练 | 状态 |
| --- | ---: | --- | --- |
| 1% Temporal NMS-RR | 14,305 | 全部安全历史与外部池均匀有放回联合采样 | 本批新训练 |
| 1% RR | 14,305 | 相同联合采样与种子 | 复用 P0 的路线 A 对照 |
| 1% random | 14,305 | 相同联合采样与种子 | 复用 P0 的随机对照 |

## 选数和预训练诊断

沿用 32 项 TIME/FEV 任务和实验 01 的安全历史切点、src-8192 的 1,430,533 个有效候选窗以及现有 4,096 维梯度投影。投影种子 0，Chronos-2 Small 公共权重修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，梯度取原公共外部池上 warmup 100 步、种子 0 的检查点。源步长 128，历史步长 64，上下文 1,024、预测长度 64。沿用有符号余弦、原参考窗顺序和源行号并列规则。每轮每个有效历史参考窗按序从尚可选的源窗中取余弦最高者。每次入选后屏蔽该轨迹所有起点差严格小于 1,088 的候选；间距等于 1,088 的半开窗口可以相接。选满 14,305 立刻停止。全程复用两个历史梯度缓存和完整源梯度缓存。GPU 分块排名后按需补充排名，不限制可选候选集。每任务单独选数，同一个 NMS-RR 选集供三个种子复用。

训练前对每任务校验窗数、源 ID、同轨迹区间零重叠，报告每窗最高余弦 P50、实际投票参考余弦 P50、独立源轨迹数、前十轨迹占比及与原 RR 的交集，并用上一批冻结的 RR 和 random 指标进行对照。选择完全去重叠的 1,088 约束和全 32 项任务。复用原实验的 12 个 CUDA MPS 工作进程配置，异常时重试未完成单元。

## 训练与评估

从相同公开权重初始化。训练种子 0、1、2，各 32 任务。BF16，1,000 优化步，有效 batch 32、micro-batch 8，AdamW，恒定学习率 1e-5，betas 0.9 / 0.999，eps 1e-8，weight decay 0.01，梯度裁剪 1.0，无 warmup。每次 32,000 个样本曝光。窗口联合池顺序和抽样调用沿用 P0，逐任务逐种子校验实际历史曝光和池大小。保持原测试切分、季节周期 96、分位数 0.1–0.9 及评估 batch 32。MASE 为主指标，WQL 为辅助指标。

报告 NMS-RR 对原 RR 和对 random 的相对变化，逐任务先平均配对种子，再对任务等权。沿用 P0 的任务自举，10,000 次、种子 0，报告 95% 区间和胜出任务数。NMS-RR 对原 RR 直接衡量这条约束的净效果，对 random 衡量改良选数的净优势；NMS 会同时改变窗口余弦、覆盖和构成，区间跨零仍可能包含有意义的效果。

## 执行

在 /root/TS-Lab-lead 运行 `scripts/exp/lead-method-search/run_p0_temporal_nms_rr.sh select` 生成选集和零训练诊断，然后运行 `scripts/exp/lead-method-search/run_p0_temporal_nms_rr.sh train` 启动配对训练。使用现有 Conda 环境 /root/autodl-tmp/rage/envs/rage-chronos2。选集、逐窗分数、训练权重、评估与完成标记在 `outputs/lead-method-search/p0-temporal-nms-rr/`，运行日志在 `logs/lead-method-search/p0-temporal-nms-rr/`。
