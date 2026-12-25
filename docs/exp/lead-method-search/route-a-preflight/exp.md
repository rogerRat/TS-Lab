# lead-method-search/route-a-preflight 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 02:05:50。时间均为北京时间。状态为已完成。

[路线 A 共享协议](../route-a-protocol.md)。使用种子 0、12 路 CUDA MPS、同一公开权重、数据、选集、优化器与评估配置，每次训练 32 步，保存并重载权重后评估全部测试窗。覆盖比例、固定混合、随机对照、四种专家和双折。

| 方案 | 范围 | 状态 |
| --- | --- | --- |
| 真实 GPU 预演 | 12 单元，含双折共 13 次训练 | 完成 |

运行 `scripts/exp/lead-method-search/run_route_a.sh --mode preflight --workers 12`，逐单元配置见 [`protocol.json`](../../../../outputs/lead-method-search/route-a/route-a-preflight/protocol.json)，产物位于 `outputs/lead-method-search/route-a/route-a-preflight/`。
