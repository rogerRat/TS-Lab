# lead-method-search/route-a-mix-rand10-seed-0 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 03:43:24，据首条任务工作日志。时间均为北京时间。状态为已完成。

按固定历史曝光独立从两池有放回采样，检验配比或匹配随机对照。外部池预算 10%，即 143,053 窗，复用实验 01 对应种子的随机池。配对对照为同任务、同种子的实验 01 的 10% refT+hist-slct（RR）。[路线 A 共享协议](../route-a-protocol.md)记录完整数据划分、梯度缓存、模型、优化器、评估和排队命令。

| 配置 | 种子 | 有效批量 / 固定历史窗 | 步数 | 状态 |
| --- | ---: | --- | ---: | --- |
| random 10%, p_ref=25% | 0 | 32 / 8 | 1,000 | 完成 |

冻结参数及 32 项任务见 [`protocol.json`](../../../../outputs/lead-method-search/route-a/route-a-mix-rand10/seed-0/protocol.json)，原始结果位于 `outputs/lead-method-search/route-a/route-a-mix-rand10/seed-0/`。比例和固定配比使用种子 0 的探索性选择；种子 1、2 沿用冻结决策。
