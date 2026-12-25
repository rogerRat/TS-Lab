# gbds1225-rq1-1/chronos-random-train-v1

2026-12-26 00:06:42 CST 启动，运行中。

三种子对应已生成的三个纯外部随机选集，每份 14,318 窗。全部从本批次相同初始 LoRA ckpt-0 开始，训练种子分别为 0/1/2。每种子训练一次，同一模型权重评估全部 32 项任务。均匀有放回，纯 SGD 1,000 步，lr 0.02，批 32／微批 8，无动量、权重衰减或裁剪。BF16 autocast 和 FP32 LoRA。评测使用固定 ref/tst 与原生训练 Loss，MASE 取 0.5，WQL 使用 0.1–0.9。每 100 步可恢复，并逐任务原子写入指标。
执行 `python -u scripts/exp/gbds1225/train_random.py --include-nonoverlap`，tmux `gbds1225-random-train`。

产物目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-random-train-v1`。
