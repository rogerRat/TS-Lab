# gbds1225-rq2-1/chronos-wrong-ref-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 02:06:28。状态 参考映射完成，训练已入队。

## 目的

Q2.1 错领域参考 Top-1%

## 方法与执行

wrong_reference.py 用 ckpt-500 安全历史原始投影梯度均值，在其他细领域任务中选余弦最小者；任务编号破同分。直接复用 donor 的 point500-max-cos.npz，每选集 14,318 窗。从 ckpt-500 原地跑 0/1/2/5/10/20/50/1000，种子 0，同一 Chronos-2 训练评测配置。汇总时与正确参考 Top-1% 和随机按任务配对。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq2-1/chronos-wrong-ref-v1`。
