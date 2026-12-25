# gbds1225-check1/data-contract-v1 结果

状态 已完成。

候选池 1,431,830 窗，其中新增 1,297 个补齐窗，1% 为 14,318 窗。32 项任务合计历史 148,479 窗，ref 和 tst 各 18,237 窗。Max-Cos = 0.50，Linear-Cos = 0.45，RR 顺序为 0、2、1。T5 配额 Chronos 14,443、LoTSA 3,102、Monash 2,433、UTSD 22。
完整序列找到 327 对跨库相同序列，均为候选池内部 Chronos/Monash。候选与 TIME/FEV 本轮完整数组比较为 0 对。尚需查子序列和变换后的重合，以及缺少原始出处的 UTSD 成员。保留候选内部重复，以维持用户确认的候选池；不将此扫描解释为已证明无泄漏。
产物 `manifest.json`、`source_window_ids.npz`、`task_window_ids.npz`、`subpool_20k.npz`、`overlap_exact_full_sequences.json`。

产物目录 `outputs/gbds1225/gbds1225-check1/data-contract-v1`。
