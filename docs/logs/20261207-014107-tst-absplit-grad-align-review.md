# tst-absplit-grad-align 结果复核

2026-12-07（北京时间）。批次在 01:28 完成，32 项齐全。读取批次 `protocol.json`、`summary.json`、`by_task.csv`、`by_family.csv` 与原批次评测，核对任务身份、完成标记、交集比例和 Jaccard。

在原 Conda 环境中使用 NumPy、pandas 和 SciPy，从逐任务表计算正反目标折差、双向平均差、任务组统计和 Spearman 相关。结果和解读写入 `docs/exp/lead-method-search/results.md`，全局索引已记录已完成状态。后续机制核验仍待设计。
