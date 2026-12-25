# lead-method-search/route-a-alpha01-hist-seed-0 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 02:08:34，据首条任务工作日志。时间均为北京时间。状态为已完成。

只使用外部历史 RR 选集训练，检验外部预算。外部池预算 1%，即 14,305 窗。配对对照为同任务、同种子的实验 01 的 10% hist-slct（RR）。[路线 A 共享协议](../route-a-protocol.md)记录完整数据划分、梯度缓存、模型、优化器、评估和排队命令。

| 配置 | 种子 | 有效批量 / 固定历史窗 | 步数 | 状态 |
| --- | ---: | --- | ---: | --- |
| alpha=1%, hist-slct (RR) | 0 | 32 / 未固定 | 1,000 | 完成 |

冻结参数及 32 项任务见 [`protocol.json`](../../../../outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-0/protocol.json)，原始结果位于 `outputs/lead-method-search/route-a/route-a-alpha01-hist/seed-0/`。比例和固定配比使用种子 0 的探索性选择；种子 1、2 沿用冻结决策。
