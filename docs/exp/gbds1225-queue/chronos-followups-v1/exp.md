# gbds1225-queue/chronos-followups-v1

> 2026-12-28 巡检。1,581/1,581 完成，0 失败，12 月 27 日 12:23 CST 正常退出。

> 2026-12-26 21:03:14 CST 巡检。运行中。已完成 838/1580 个单元，当前失败 0 个。

2026-12-26 00:16:55 CST 实际启动。 状态 运行中。

统一依赖队列。

计划 1580 个单元，常驻 tmux `gbds1225-followups`。按依赖文件派发，最多四个调度槽，与上一轮随机评测共享此四槽。热身及原四路缓存独立运行。每个单元持有自己的执行锁，发现失败记录至 attempts.json 并尝试重启。队列首次运行失败已归档，修复训练入口导入顺序后在 00:16:55 恢复。

入口 `python -u scripts/exp/gbds1225/queue_plan.py` 和 `python -u scripts/exp/gbds1225/followup_queue.py`，计划位于 `plan.json`，动态状态位于 `status.json`。

所有新训练单元使用 Chronos-2 Small 修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，本批次初始 LoRA r=16、alpha=32，种子 a=0。默认 1,000 步，纯 SGD 0.02，无动量、权重衰减或裁剪，批 32／微批 8，BF16 autocast、FP32 LoRA 权重。外部选择预算 14,318。训练与评测 Loss 使用模型原生 13 分位；MASE 取 0.5，WQL 取 0.1–0.9。ref 与 tst 使用冻结索引和固定评测种子 0。训练入口 `scripts/exp/gbds1225/train_cells.py`，每 100 步及末步保存恢复状态。

产物目录 `outputs/gbds1225/gbds1225-queue/chronos-followups-v1`。
