# gbds1225-check1/chronos-projection-20k-v1

2026-12-25 创建并启动，首次启动 23:52:07 CST。状态 已完成。

## 目标与设计

Chronos-2 完整 FP32 梯度与 4,096 维排序。

Chronos-2 Small 冻结修订和 LoRA r=16、alpha=32、种子 0，在现生成的 ckpt-0 权重位置运行。候选是 T5 的 20,000 窗，每任务从固定 ref 抽样中取首个窗作为共同梯度锚点。原生 13 分位损失，FP32 backward，关闭 TF32。用同一 VJP 计算完整梯度和 CountSketch，比较完整 FP32、投影 FP32 和量化为 BF16 后以 FP32 累积三种余弦排序。按任务报告 Spearman、top 1% 留存率、余弦绝对误差，检查单样本梯度和 SGD 更新内积符号。
执行 `python -u scripts/exp/gbds1225/projection_audit.py`。tmux `gbds1225-check1-projection`。候选分层和单锚点用于技术检查。跨模型与跨热身检查点复核仍待执行。

输出目录 `outputs/gbds1225/gbds1225-check1/chronos-projection-20k-v1`。
