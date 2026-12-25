# CPU 范数体检和满配梯度压力测试启动

- CPU 批次 `lead-method-search/p0-gradient-weight-audit` 于北京时间 23:35:39 完成。完成源池缓存全量范数、272 次 CPU 原始梯度抽样及 32 项任务 × 3 种子的历史配比分桶。图像与报告链接经过核验。
- 用户确认满配批次 `lead-method-search/p0-fullgrad-pressure` 的 9 项分层任务、三个种子、含 P0 random 的共同 10% 池、完整时间去重和各点 P05 阈值，并追加六组历史窗跨检查点自余弦、原始范数 P05/P10/P20。
- 新增压力测试入口 `scripts/exp/lead-method-search/run_p0_fullgrad_pressure.sh`。远程验证了任务分层、Adam 零输入差分、相同历史窗六对余弦以及范数分位数，经 tmux 会话 `lead-p0-fullgrad-pressure` 提交。25/50/75/100 步均保存，100 步权重逐值复现归档 warmup。
- 队列按梯度、选集及补充诊断、27 次配对重训依次执行。 [CPU 结果](../exp/lead-method-search/p0-gradient-weight-audit/results.md) · [压力测试设计](../exp/lead-method-search/p0-fullgrad-pressure/exp.md) · [压力测试状态](../exp/lead-method-search/p0-fullgrad-pressure/results.md)
