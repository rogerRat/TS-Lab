# gbds1225-rq2-3/chronos-point500-cross-v1

2026-12-26 入队，等待实际启动。 状态 已排队。计划 163 个执行单元。

检查点起点 2×2 的补充格。

复用 RQ2.1 的 500→500。补 500→0 三种子，0→0 与 0→500 单种子。0 起点测到 500 步，500 起点早期测到 50 步，所有 Top 曲线按同起点同种子随机配对。按任务自动接续分数产物。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq2-3/chronos-point500-cross-v1`。
