# 实验结果逻辑树

当前材料围绕一个问题组织： **在固定时序基础模型后训练预算下，怎样用参考数据做梯度选数，以及怎样检验选数收益能迁移到待预测目标？**

- [安全历史选数怎样改善后训练](historical-selection/README.md) · 固定信息边界，检查原始 RR、外部候选预算、历史曝光与专家聚合。P0 结果归入外部候选预算，历史曝光节点引用同一批次。
  - [外部候选保留多少](historical-selection/source-budget/results.md)
  - [历史窗口应看到多少次](historical-selection/history-exposure/results.md)
  - [参考专家怎样组织](historical-selection/reference-experts/results.md)
  - [梯度选数能否拉开同预算随机选集](historical-selection/selection-quality/results.md)
- [真实测试参考的优势怎样解释](test-reference/README.md) · 比较梯度符号、目标重合与梯度空间诊断。
  - [内积的符号有什么作用](test-reference/score-sign/results.md)
  - [参考目标分开后还有多少收益](test-reference/target-separation/results.md)
  - [梯度与选集能否解释任务差异](test-reference/gradient-alignment/results.md)
- [历史能否构造更好的未来参考](future-proxies/README.md) · 比较评分外推与已封存的伪未来构造。
  - [近期加权与评分外推](future-proxies/score-forecasting/results.md)
  - [检索后续窗口与代理推演](future-proxies/retrieval-and-teacher/results.md)

[0201 实验总表](../../0201-实验.md#批次总表) · [运行进度与批次协议](../../EXP.md) · [逐批结果索引](../../RESULTS.md)

## 维护方式

在实验运行时用完整批次代号登记协议、状态和机器产物，问题归属可以待核验。原始检查点、指标和日志仍按运行代号解析。结果核验后，将该批次挂到最贴近它所回答问题的分支；其他分支直接引用同一记录。重整问题树时更新分支导航和索引，无需改变批次代号。新增分支应写出当时的问题、实际测试、可复查结果、解释以及影响推断的限制。可将未完成或结果不足的工作挂到对应问题，状态以运行记录为准。
