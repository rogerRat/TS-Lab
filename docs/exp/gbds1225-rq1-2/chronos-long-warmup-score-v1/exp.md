# gbds1225-rq1-2/chronos-long-warmup-score-v1

2026-12-28 创建并更新。启动 CST 待启动。状态 已入队。

## 目的

Q1.2-4 长热身梯度与打分

## 方法与执行

复用同一 Chronos-2 热身轨迹的 ckpt-4000/6000。gradient_cache.py 逐点四路生成冻结 4,096 维 BF16 梯度索引，随后 long_warmup_score.py 对任务 03、07、09、18、23、25、26、31 用全部安全历史重放 Max-Cos。跨检查点先平均同一窗对余弦，再取参考窗最大。参考数与主表一致，选集 14,318。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq1-2/chronos-long-warmup-score-v1`。
