# gbds1225-rq2-1/chronos-point500-curves-v1

> 2026-12-26 21:03:14 CST 巡检。部分完成。已完成 3/483 个队列单元。

2026-12-26 00:16:57 CST 实际启动。 状态 运行中。计划 483 个执行单元。

原地效用、十分位与低分剔除。

从 ckpt-500 原地训练，测 0/1/2/5/10/20/50/1000 步的 ref/tst。均匀随机和 Top-1% 三种子，十个十分位、低分剔除单种子；低分剔除同步补 ckpt-0 起步的末步。随机纯外部模型每种子跨任务共用。保存种子 0 的 Top/随机轨迹早期检查点供 RQ2.2。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq2-1/chronos-point500-curves-v1`。
