# RQ10 实验结果记录（`less-lora-v0-dynamic/rq10`）

- **更新时间**：2026-12-22 19:02
- **当前状态**：Pure SGD 队列运行中（`384/768`，**Seed 0 全 32 任务 256/256 已完成**，Seed 1 已完成 128/256）。
- **结果文件**：`outputs/less-lora-v0-dynamic/rq10-sgd/paired-n32-s1.json`

## Seed 0 全 32 任务中期快照（Pure SGD，双节点配对）
- **总体结论**：8 变体在 `budget` 与 `step1000` 上均未显著优于同模式随机（最优 `dyn-slct-top25-r1` `budget` 为 `−0.71%/−0.80%` 跨零，`step1000` 为 `−0.10%/+0.13%`；`union` 全部 4 变体 `step1000` 相对 `union-rand` 为 `+0.68% ~ +1.78%`）。
- **按 `refT` 是否有益分层**：`refT` 有益 14 任务上 `dyn-slct-top25-r1` 相对随机 `−1.15% / −0.97%`；`refT` 过拟合 18 任务上反劣 `+0.72% / +1.00%`。
- **`slct` vs `union`**：绝对性能（vs `zero-shot`）仍为 `dyn-union` 更优（`−1.14% ~ −2.36%` vs `−0.19% ~ +0.77%`）；相对同模式随机的净增益为 `slct > union`。
- **`top25` vs `filter_bot25`**：`slct` 下 `top25 > bot25`；`union`（`step1000`）下 `bot25 > top25`（`+0.68%/+0.33%` vs `+1.28%/+0.48%`）。
- **`dyn(union)` vs `refT`**：全 32 任务 `dyn(union)` 显著优于 `refT`（`−3.22% ~ −4.33%` / `−6.26% ~ −7.01%`，但略弱于 `union-rand` `−4.90% / −7.30%`）；但在 `refT` 有益的 14 项任务上**不存在 `dyn(union) > refT`**（`+3.40% ~ +4.40%`，`union-rand` 亦为 `+2.14%`）；收益全部来自 `refT` 过拟合的 18 项任务（`−9.14% ~ −10.36%`）。
