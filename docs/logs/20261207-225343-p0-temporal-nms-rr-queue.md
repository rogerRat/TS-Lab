# 2026-12-07 Temporal NMS-RR 队列提交

- 批次为 `lead-method-search/p0-temporal-nms-rr`。北京时间 22:49:57 开始真实选数，22:53:43 提交 tmux 队列 `lead-p0-temporal-nms-rr`。训练队列阻塞等待选数锁释放，选集通过 32 项任务的完整性检查后自动执行 96 次配对重训。
- 开发并检查了选择、重训、报告和启动脚本，复用了 Route A 的训练队列与 P0 现有对照。验证了余弦同分的源 ID 决胜、候选补充、间距恰为 1,088 和源轨迹边界。用原 RR 重放全部 P0 配对协议和任务自举，核实 RR 对随机的 MASE 为 −0.198%。
- 使用 12 个 CUDA MPS 工作进程，异常时复用原队列对未完成单元的重试。队列每完成一个种子自动写入配对结果和实验索引。提交确认后停止人工巡检。 [批次设计](../exp/lead-method-search/p0-temporal-nms-rr/exp.md) · [批次结果](../exp/lead-method-search/p0-temporal-nms-rr/results.md)
