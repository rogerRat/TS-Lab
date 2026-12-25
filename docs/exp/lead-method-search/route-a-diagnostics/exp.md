# lead-method-search/route-a-diagnostics 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 02:04，首次 CPU 阶段。时间均为北京时间。状态为已完成。

[路线 A 共享协议](../route-a-protocol.md)。按种子 0 训练记录用历史抽样次数除以 32,000，读取原测试奇偶折窗口数、单位投影余弦差、三种子交叉评测相对历史 RR 的改善率。使用冻结的 32 项任务和既有指标，训练步数为 0。

| 输入 | 数量 | 状态 |
| --- | ---: | --- |
| 冻结任务及缓存指标 | 32 | 完成 |

入口是 `scripts/exp/lead-method-search/run_route_a.sh --mode preflight --workers 12` 的 CPU 阶段，协议见 [`protocol-initial-diagnostic.json`](../../../../outputs/lead-method-search/route-a/protocol-initial-diagnostic.json)，结果写入 `outputs/lead-method-search/route-a/route-a-diagnostics/`。
