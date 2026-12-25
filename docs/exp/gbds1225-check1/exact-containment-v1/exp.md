# gbds1225-check1/exact-containment-v1

2026-12-25 23:55:08 CST 启动，已完成。

T4 检查候选池与 32 项 TIME/FEV 下游之间的原始轨迹精确包含。双向查找整个短序列是否在长序列中连续出现，序列最短 64 点，定位用绝对幅值最大有限点与三个辅助位置，逐点验证值相等，NaN 位置须一致。每有方向的序列对至多报告一个命中。
执行 `python -u scripts/exp/gbds1225/overlap_audit.py`。

产物目录 `outputs/gbds1225/gbds1225-check1/exact-containment-v1`。
