# 实验入口

实验代号为 `lead-v0-gradient-alignment`，全部 32 个任务统一归入 `lead-v0-gradient-alignment` 批次。

设置见 [exp.md](exp.md)，结果见 [results.md](results.md)，任务见 [tasks.md](tasks.md)。

正式产物：`outputs/lead-v0-gradient-alignment/`。完整配置为 experiment.yaml，四张结果 CSV 位于 tables/。rr、linear 是选择机制，目录分别使用 selector-01、selector-02。

校验与刷新：`python -u scripts/ops/archive_lead.py --check`。该命令不启动训练。
