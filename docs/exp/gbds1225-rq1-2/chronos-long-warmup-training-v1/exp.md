# gbds1225-rq1-2/chronos-long-warmup-training-v1

2026-12-28 创建并更新。启动 CST 待启动。状态 已入队。

## 目的

Q1.2-4 长热身 8 任务微调

## 方法与执行

八项任务以对应长热身 1% 选集从 ckpt-0 做 1,000 步纯 SGD，机制种子 0，训练参数和双域评测与主表一致。与 100+500 主表 LETS 及种子 0 随机做配对。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq1-2/chronos-long-warmup-training-v1`。
