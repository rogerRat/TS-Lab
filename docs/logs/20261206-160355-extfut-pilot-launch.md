# extfut 开发、验证和先导启动

记录时间 2026-12-06 16:03:55（北京时间）。实验为 lead-method-search，批次为 extfut-pilot。

- 新增近期加权、Holt 外推和岭回归外推，接入 RR 与 linear。实现使用 20% 相对外推步数、至少一步、受计划测试窗口数约束。详细规则和参数见[先导设计](../exp/lead-method-search/exp.md)；更新[方法草案](../lead.md)相关小节。
- 暂停并封存 pxyfut，移除 retfut 活跃源码、配置与临时审计入口。历史日志和结果保留。共享数据加载器增加只读安全历史窗口模式。
- 预检核对 8 项任务、同种子对照、热身权重和源梯度缓存。选数、协议和心跳合计 28 项测试通过。Holt 在 fev/015-epf_pjm 的 RR 与 linear 各完成 143053 个窗口的选数、2 步训练及滚动评估，短测结果位于 outputs/lead-method-search/extfut-pilot/smoke/。
- 先导初次启动于 2026-12-06 16:01:58。为使全程使用带入口和阶段的项目日志格式，在加载源梯度阶段发出中断并续启。正式运行于 16:03:29 启动，tmux 会话 extfut-pilot，使用共享 rage-chronos2 环境。启动命令为 ，当前日志为 logs/lead-method-search/extfut-pilot/pipeline_20261206160331.log。
- 组合总数 48。指标和进度由运行入口写入[结果](../exp/lead-method-search/results.md)，并同步全局进度和结果索引。先导结束后等待用户决策。

启动命令补记

```bash
python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --pilot
```
