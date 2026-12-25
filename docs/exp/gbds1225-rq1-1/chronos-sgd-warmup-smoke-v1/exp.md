# gbds1225-rq1-1/chronos-sgd-warmup-smoke-v1

2026-12-26 00:00:09 CST 启动，已完成。

来自用户确认的 GBDS 候选索引，新建 Chronos-2 Small 原始修订。LoRA r=16、alpha=32，Q/K/V/O 与 MLP，LoRA dropout 0，骨干 dropout 0.1。纯 SGD，lr=0.02，无动量、无权重衰减、无裁剪，有效批 32、微批 8、种子 0。BF16 autocast 与 FP32 LoRA 权重，训练调用模型原生 13 分位 Loss。均匀有放回采样。冒烟池含 32 个完全窗和 32 个补齐窗，训练 2 步，保留 0/1/2。

执行 `python -u scripts/exp/gbds1225/sgd_warmup.py --smoke`。

产物目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-sgd-warmup-smoke-v1`。
