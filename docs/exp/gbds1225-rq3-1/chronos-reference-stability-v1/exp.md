# gbds1225-rq3-1/chronos-reference-stability-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 02:01:30。状态 描述性结果完成，重排已入队。

## 目的

Q3.1-3/4 信噪比与参考分半

## 方法与执行

reference_stability.py 离线读取 Chronos 已冻结的两点 BF16 4,096 维原始 SGD 梯度。分别在历史及测试计算均值平方范数除平均残差平方范数。连续同轨按起点每 16/32/64/128 窗分块，保留末尾短块，各聚合单位等权。只有一个聚合单位或零方差时 SNR 未定义。历史以 NumPy 种子 0 随机按窗切半，报告两半均值余弦；全池以两检查点余弦先平均再按两半各自取 max，比较 Spearman 和 Top-14,318 Jaccard。种子和短块口径已记录。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq3-1/chronos-reference-stability-v1`。
