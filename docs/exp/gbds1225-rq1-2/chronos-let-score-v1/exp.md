# gbds1225-rq1-2/chronos-let-score-v1

> 2026-12-28 巡检。已完成 1/1 个队列单元。

> 2026-12-26 21:03:14 CST 巡检。已完成。已完成 1/1 个队列单元。

2026-12-26 入队，等待实际启动。 状态 等待缓存。计划 1 个执行单元。

LETS 与 Linear 选集打分。

等待 ckpt-100 和 ckpt-500 SGD 缓存。两检查点使用同一候选窗和参照窗，平均配对分数再取 Max 或 Linear。采用全部任务安全历史，测试梯度不参与评分。保留 Max-Cos、Linear-Cos、Linear-Dot、ckpt-500 单点 Max-Cos。候选按分块 GPU 矩阵运算，BF16 输入、FP32 输出规约。分数同值使用候选行排序，候选零范数排除。同步生成轨迹配额、整窗不重叠、ckpt-500 分位及低分剔除选集。

命令 `python -u scripts/exp/gbds1225/score_cache.py`。RR 独立于本轮打分与训练。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-rq1-2/chronos-let-score-v1`。
