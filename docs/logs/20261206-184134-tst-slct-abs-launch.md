# tst-slct-abs 正式批次提交

北京时间 2026-12-06 18:40 提交 `lead-method-search/tst-slct-abs`。历史选集只有测试参考窗口 ID，用户确认仅补算该侧梯度。复用实验 01 源梯度分片、32 项任务、训练设置与评测口径。正式运行预检前已通过候选池并列顺序、正负方向排序、并列排名、配对胜场及所有冻结对照指标读取检查。

在 `lead-tst-slct-abs` tmux 会话内执行 `bash scripts/exp/lead-method-search/run_tst_slct_abs.sh --workers 12 --rank-workers 8`。新增批次入口、报告脚本及启动脚本位于 `scripts/exp/lead-method-search/`，共享选数代码新增默认关闭的 `absolute_similarity` 参数。过程日志与产物分别位于项目 `logs/` 和 `outputs/` 对应批次目录。
