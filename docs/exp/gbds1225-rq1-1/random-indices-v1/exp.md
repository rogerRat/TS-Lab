# gbds1225-rq1-1/random-indices-v1

2026-12-25 创建并启动，首次启动 23:50:02 CST。状态 选集已完成。

## 目标与设计

1% 纯外部均匀随机选集。

从已核对的候选池无放回均匀选 14,318 窗。NumPy PCG64 的种子为 0、1、2，每个种子对应一份独立选集，供两模型各任务复用。初始权重与正式训练计划仍按统一配置。此批次只产出选择索引。
执行 `python -u scripts/exp/gbds1225/random_controls.py`。

输出目录 `outputs/gbds1225/gbds1225-rq1-1/random-indices-v1`。
