# gbds1225-rq1-1/chronos-zero-shot-v2

2026-12-25 创建并启动，首次启动 23:53:04 CST。状态 历史试跑。

## 目标与设计

Chronos-2 九分位双域零样本。

Chronos-2 Small 固定模型修订、BF16、RTX 4080、批大小 32。ref 为种子 0 每任务无放回等数抽样，tst 为完整测试；每域 18,237 窗。Loss 取 Chronos 原生头的 0.1 至 0.9 共九个预测，沿用其归一化 pinball 损失及分位求和。MASE 与 WQL 口径沿用首轮。无训练选择或随机微调种子。测试仅作基线评估。
执行 `python -u scripts/exp/gbds1225/zero_shot.py`。tmux `gbds1225-rq1-zero-v2`。MASE 固定滞后 96 沿用仓库，未另作任务频率调参。

输出目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-zero-shot-v2`。
