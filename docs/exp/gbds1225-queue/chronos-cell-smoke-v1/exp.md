# gbds1225-queue/chronos-cell-smoke-v1

2026-12-26 00:17:06 CST 实际启动。 状态 已完成。

逐步评测及检查点冒烟。

任务 07，种子 0，从 ckpt-500 起跑一训练步。第 0 与 1 步各评测 25 个 ref 窗及 25 个 tst 窗，保留第 1 步权重。

命令 `python -u scripts/exp/gbds1225/train_cells.py --batch gbds1225-queue/chronos-cell-smoke-v1 --cell warmstart-observe --mode selected --point 500 --seed 0 --task 7 --steps 1 --observe 0 1 --keep 1`。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-queue/chronos-cell-smoke-v1`。
