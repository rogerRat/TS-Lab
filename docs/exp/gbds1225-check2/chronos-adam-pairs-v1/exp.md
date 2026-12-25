# gbds1225-check2/chronos-adam-pairs-v1

2026-12-25 创建并启动，首次启动 23:49:27 CST。状态 试跑已完成。

## 目标与设计

冻结 Adam 状态与原始梯度相似度。

Chronos-2 Small 固定公开修订，LoRA r=16、alpha=32、dropout 0，Q/K/V/O 与 MLP。RTX 4080 上用 FP32 与原生 13 分位训练损失在新候选池均匀有放回热身 32 步。Adam 学习率 1e-5，beta=(0.9, 0.999)，eps=1e-8，权重衰减 0，有效批 32，微批 8，种子 0。试跑配置供确认，主表仍用纯 SGD。
同一新权重上从每任务安全历史无放回抽 32 窗，与候选池无放回抽取的 1,024 窗配对；两侧分别计算原始梯度及冻结 Adam 状态的下一步偏差修正更新，CountSketch 4,096 维，种子 0。成对比较余弦，只报告两个方法共同有效的窗对。
执行 `python -u scripts/exp/gbds1225/chronos_audit.py --adam-lr 0.00001 --warmup-steps 32`。

输出目录 `outputs/gbds1225/gbds1225-check2/chronos-adam-pairs-v1`。
