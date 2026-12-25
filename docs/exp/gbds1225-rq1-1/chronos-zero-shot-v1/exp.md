# gbds1225-rq1-1/chronos-zero-shot-v1

2026-12-25 创建并启动，首次启动 23:50:49 CST。状态 历史试跑。

## 目标与设计

Chronos-2 初次双域零样本。

使用冻结 Chronos-2 Small、BF16、批大小 32，安全历史和测试各 18,237 窗。初版代码沿用模型全部原生 13 个分位点计算 Loss。MASE 沿用仓库滞后 96 且用安全历史差分作分母，WQL 用 0.1 到 0.9 九分位。这是后续九分位修正前的记录。

输出目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-zero-shot-v1`。
