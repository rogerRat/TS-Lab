# gbds1225-rq1-1/chronos-gradient-cache-v1

> 2026-12-28 巡检。已完成 1/1 个队列单元。

> 2026-12-26 21:03:14 CST 巡检。已完成。ckpt-0/100/500 各完成 350 候选分片与 32 项历史、测试缓存。

2026-12-26 00:05:53 CST 启动，运行中。

从本批次热身已经发布的 ckpt-100 与 ckpt-500 载入严格一致的模型状态。每个检查点两路共四路，单路 CPU 线程数 1，梯度微批 8。用 Chronos-2 原生 13 分位逐窗分解计算原始梯度，保持 BF16 autocast 与 FP32 LoRA。种子 0 CountSketch 投影 4,096 维，以 BF16 位模式写入，另存 FP32 原始梯度范数和 Loss。按任务先算 148,479 个安全历史窗和 18,237 个测试窗，再算 1,431,830 个候选窗。测试梯度存放在独立目录，供未来标签诊断组。候选按 4,096 窗分片，从冻结索引取窗。每个分片／任务原子写入，重启跳过已有文件，检查点和双检查点全部完成时分别写完成标记。
执行 `python -u scripts/exp/gbds1225/gradient_cache.py --lanes-per-point 2`，tmux `gbds1225-gradient-cache`。

产物目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-gradient-cache-v1`。
