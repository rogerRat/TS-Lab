# P0 联合池对照预演与提交

2026-12-07 15:38:50（北京时间），`/root/TS-Lab-lead`，批次 `lead-method-search/p0-union-controls`。

- 校验 32 项冻结任务、外部选集 ID 与大小、三个种子对应的三组历史对照。按原种子重放 192 次均匀联合抽样，历史抽样计数全部匹配。26 项现有测试通过；另外验证了 1% 随机抽样和配对报告。
- 在 RTX 4080 上以 8、12、16 个 CUDA MPS 进程分别实跑相同的 24 个训练和完整评估单元。每单元 32 步，计时分别为 39.6、34.6、37.1 秒。最大评估任务含 6,316 窗。预演产物位于 `outputs/lead-method-search/p0-union-controls/preflight/`。
- 新增 `run_p0_union_controls.py`、`run_p0_union_controls.sh`、`p0_union_controls_records.py`，复用并扩展 `run_route_a.py` 的精确比例选池与并发训练接口。
- 正式提交命令为 `scripts/exp/lead-method-search/run_p0_union_controls.sh --mode queue --workers 12`，由 tmux 会话 `lead-p0-union-controls` 承载。计划 480 个训练评估单元，日志位于 `logs/lead-method-search/p0-union-controls/launcher.log`。每个种子完成后自动生成配对指标并更新文档。正式指标待产出。
