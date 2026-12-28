# gbds1225-rq1-3/chronos-exposure-reft-v1

> 2026-12-28 巡检。已完成 32/32 个队列单元。

> 2026-12-26 21:03:14 CST 巡检。已完成。已完成 32/32 个队列单元。

2026-12-26 入队，等待实际启动。 状态 已排队。计划 32 个执行单元。

匹配本地曝光的 refT。

32 任务单种子，仅训练本地历史，步数为 max(1, round(1000 × M/(M+14318)))。按任务配对 RQ1.2 的 union-rand 和 RQ1.1 的 refT。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq1-3/chronos-exposure-reft-v1`。
