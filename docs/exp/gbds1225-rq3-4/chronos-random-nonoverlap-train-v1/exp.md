# gbds1225-rq3-4/chronos-random-nonoverlap-train-v1

2026-12-26 00:06:42 CST 启动，运行中。

用同一种子 0 排列和冻结预算生成的 14,318 个非重叠窗，训练和评测协议与 RQ1.1 随机三种子一致。比较可直接复用 RQ1.1 的普通随机种子 0；不重复训练相同对照。两组均为纯外部。源轨迹内 1,088 点整窗不得重叠。
执行 `python -u scripts/exp/gbds1225/train_random.py --include-nonoverlap`，tmux `gbds1225-random-train`。

产物目录 `outputs/gbds1225/gbds1225-rq3-4/chronos-random-nonoverlap-train-v1`。
