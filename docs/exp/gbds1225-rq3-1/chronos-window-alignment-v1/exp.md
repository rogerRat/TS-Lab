# gbds1225-rq3-1/chronos-window-alignment-v1

2026-12-26。状态 已完成。

新版 Q3.1-5。枚举同任务内部无序不自配窗对，以及历史到测试窗对。用 ckpt-100 和 ckpt-500 同窗对余弦平均，单独汇总剔除同轨 1,088 点重叠后的分布。保存 0.05 作图格宽，分位数按 0.001 细格宽定位，量化误差约 ±0.0005。外部组复用 Top-1% 实际得分，每对余弦与每候选规约分数是不同统计量，结果用作描述性标尺。
执行 `python -u scripts/exp/gbds1225/alignment_geometry.py`。

产物目录 `outputs/gbds1225/gbds1225-rq3-1/chronos-window-alignment-v1`。
