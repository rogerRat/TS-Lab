# lead-method-search/route-a-alpha02-union-seed-1 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 05:05:31，据首条任务工作日志。时间均为北京时间。状态为已完成。

合并全部安全历史与外部选集，均匀有放回采样，检验候选预算或专家聚合。外部池预算 2%，即 28,610 窗。配对对照为同任务、同种子的实验 01 的 10% refT+hist-slct（RR）。[路线 A 共享协议](../route-a-protocol.md)记录完整数据划分、梯度缓存、模型、优化器、评估和排队命令。

| 配置 | 种子 | 有效批量 / 固定历史窗 | 步数 | 状态 |
| --- | ---: | --- | ---: | --- |
| alpha=2%, refT + hist-slct (RR) | 1 | 32 / 未固定 | 1,000 | 完成 |

冻结参数及 32 项任务见 [`protocol.json`](../../../../outputs/lead-method-search/route-a/route-a-alpha02-union/seed-1/protocol.json)，原始结果位于 `outputs/lead-method-search/route-a/route-a-alpha02-union/seed-1/`。比例和固定配比使用种子 0 的探索性选择；种子 1、2 沿用冻结决策。
