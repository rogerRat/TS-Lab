# 检索后续窗口和代理推演

## 当时要回答的问题
从候选库检索相似历史之后的窗口，或用历史微调代理预测未来，能否构造对选数有用的伪未来梯度？

## 实际测试与历史结果
旧历史批次包含 `retfut` 和 `pxyfut` 两条路线，每条两个分支、各 8 项先导，合计 32 组。计划全量 384 组，追加阶段在准备时中断。检索路线遇到低变化窗口的梯度有效性问题，代理路线遇到安全历史尾部缺少有限上下文。

## 解读与边界
`retfut` 退役，`pxyfut` 暂停封存。旧指标文件此前清理，现存设计和日志支持追溯规模与故障，现有材料无法比较这两条路线的全量误差。历史 normalized-loss 是配置，未登记独立评测产物。

- [代理源码与配置封存](../../../lead-method-search/archive/pxyfut/README.md)

<!-- EVIDENCE START -->
## 正式批次与证据

| 实验代号 | 批次代号 | 问题 | 结论 | 设计与结果 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `lead-method-search` | 候选后续检索或历史代理推演能否构造有效的伪未来梯度？ | 先导 32/384 组（各 16），全量追加中断。正式旧指标已清理。 | [设计](../../../lead-method-search/lead-method-search/exp.md) · [结果](../../../lead-method-search/lead-method-search/results.md) |
<!-- EVIDENCE END -->
