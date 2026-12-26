# gbds1225-alignment/chronos-score-report-v1

2026-12-26。状态 已回填。

针对新版 Q1.1-9、Q1.1-10、Q1.2-6 和 Q2.1-3，使用全部 32 项 Chronos-2 的冻结得分与入选行号。外部池 1,431,830 窗，预算 14,318，0.05 格宽。全池的零范数得分按非有限值排除并逐任务记账。gain 为 100 × (随机误差 − 选集误差) / 随机误差，同任务同种子配对，再平均三种子。相关性仅使用三种子齐全的任务。高低组以各方法的选集平均余弦预先定组。Q2.1 使用单点 ckpt-500 和固定 D1–D10 行号输出均值、中位数和边界。
执行 `python -u scripts/exp/gbds1225/alignment_report.py`。

产物目录 `outputs/gbds1225/gbds1225-alignment/chronos-score-report-v1`。
