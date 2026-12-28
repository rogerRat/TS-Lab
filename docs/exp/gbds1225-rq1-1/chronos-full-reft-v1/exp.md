# gbds1225-rq1-1/chronos-full-reft-v1

> 2026-12-28 巡检。已完成 99/99 个队列单元。

> 2026-12-26 21:03:14 CST 巡检。部分完成。已完成 96/99 个队列单元。

2026-12-26 00:16:57 CST 实际启动。 状态 运行中。计划 99 个执行单元。

全池与安全历史基线。

3 个全池种子各训练一份模型并评测 32 项任务。refT 对 32 项任务分别训练 3 个种子，只用各自全部安全历史。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-full-reft-v1`。
