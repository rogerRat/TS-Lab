# less-lora-v0-sgd-sgd/rq7-mechanism

2026-12-10 立项。依次执行静态对齐、下游训练漂移、热身轨迹漂移。实验设置、假设、任务、样本采样规则与指标见 [正文第 8 节](../../less-lora-v0/less_lora_v0.md#8-双侧-sgd-选数的机制诊断rq7)。

| 阶段 | 规模 | 状态 |
| --- | --- | --- |
| 静态对齐 | 两检查点 × 32 项任务 × 六组选集 | 待运行 |
| 下游微调漂移 | 4 项任务 × 2 个组 × 7 个训练步，种子 0 | 待运行 |
| 热身梯度漂移 | 一条 AdamW 轨迹，11 个检查点，候选、历史、测试三组同窗 | 待运行 |

同一 GPU 使用原 RQ6 运行锁。待当前队列结束且 RQ6 正式完成后自动按顺序运行。Conda 环境使用 rage-chronos2，入口为 scripts/exp/less-lora/launch_rq7.sh。投影与微调漂移使用 4 个工作进程，逐阶段保留墙钟、逐点产物与完成标记。输出位于 outputs/less-lora-v0-sgd-sgd/followups/rq7-mechanism，运行日志位于 logs/less-lora-v0-sgd-sgd。报告与正文由同一批实测文件生成。
