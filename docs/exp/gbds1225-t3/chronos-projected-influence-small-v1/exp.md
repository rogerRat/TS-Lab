# gbds1225-t3/chronos-projected-influence-small-v1

2026-12-28。已入队，闭式逆矩阵对照通过。

在冻结 CountSketch 空间用原始 SGD 梯度的经验 Fisher，各点测试相对阻尼 1e-4/1e-3/1e-2 倍平均对角元，Cholesky 白化后按候选侧自影响归一化。任务 03/07/09/25，比较 20k 子池的 Top-200 稳定性。该方法继承 LoGra/RelatIF 影响打分思想，保留 GBDS 的 CountSketch 而非原始 LoGra 专用投影。

产物 `outputs/gbds1225/gbds1225-t3/chronos-projected-influence-small-v1`。
