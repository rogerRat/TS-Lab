# 历史能否构造更好的未来参考

本分支保留三条方法路径的测试证据和中断记录。共同问题是能否利用安全历史与外部候选，构造更接近未来目标的评分信号。

- [近期加权与评分外推](score-forecasting/results.md) · 定向八任务的三种子对照。
- [候选检索与代理推演](retrieval-and-teacher/results.md) · 旧先导、异常及历史材料。

## 实验与批次

| 实验代号 | 批次代号 | 问题 | 结论 | 证据 |
| --- | --- | --- | --- | --- |
| `lead-method-search` | `lead-method-search` | 候选后续检索或历史代理推演能否构造有效的伪未来梯度？ | 先导 32/384 组（各 16），全量追加中断。正式旧指标已清理。 | [结果](../../lead-method-search/lead-method-search/results.md) |
| `lead-method-search` | `extfut-pilot` | 近期加权、Holt 和岭回归能否改善同选法的静态历史基线？ | 48 组先导纳入 144 组三种子结果。三种子 recency/linear 相对同选法基线 −1.791% MASE、−2.145% WQL。 | [结果](../../lead-method-search/extfut-pilot/results.md) |
