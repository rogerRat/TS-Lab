# gbds1225-rq3-4/chronos-let-overlap-v1

> 2026-12-28 巡检。已完成 128/128 个队列单元。

> 2026-12-26 21:03:14 CST 巡检。部分完成。已完成 114/128 个队列单元。

2026-12-26 入队，等待实际启动。 状态 等待逐任务打分。计划 128 个执行单元。

整窗去重与轨迹配额。

复用标准 LETS 和已启动的两组随机对照。每任务补 LETS 贪心整窗不重叠的种子 0，并按未去重 LETS 的每轨迹数量构造并训练三种子轨迹配额随机。每组统一 14,318 窗。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq3-4/chronos-let-overlap-v1`。
