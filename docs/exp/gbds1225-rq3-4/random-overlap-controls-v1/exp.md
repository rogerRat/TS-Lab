# gbds1225-rq3-4/random-overlap-controls-v1

2026-12-25 创建并启动，首次启动 23:50:03 CST。状态 选集已完成。

## 目标与设计

滑窗 2×2 的随机两格。

固定候选池及选择预算 14,318。两格使用同一份种子 0 的均匀随机排列。普通随机取前 K 个。整窗贪心按顺序接纳与同轨已选 1,088 点半开区间均不相交的窗。补齐窗使用含 NaN 前缀的坐标区间，公共左端由负起点表达。滑窗重叠使用相邻起点计数。
执行 `python -u scripts/exp/gbds1225/random_controls.py`。

输出目录 `outputs/gbds1225/gbds1225-rq3-4/random-overlap-controls-v1`。
