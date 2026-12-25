# lead-method-search/tst-slct-abs 实验结果

[批次设计](exp.md)。

<!-- TST-SLCT-ABS START -->
## tst-slct-abs 诊断消融

截至 2026-12-06 19:19:37（北京时间），32 任务 × 3 种子全部完成。
每任务先平均三个种子，各任务等权。MASE 季节尺度 96。每个指标在五种方法内排名，并列取平均名次。
逐任务按原始分数计算胜平负。两种 tst-slct 方法均使用测试目标选数。

| 方法 | MASE 平均排名 | WQL 平均排名 |
| --- | ---: | ---: |
| tst-slct-abs (rr) | 3.6562 | 3.5938 |
| tst-slct (rr) | 1.2812 | 1.5938 |
| hist-slct (rr) | 3.1250 | 2.8750 |
| random | 3.5000 | 3.5312 |
| zero-shot | 3.4375 | 3.4062 |

| 对照 | MASE 胜/平/负 | WQL 胜/平/负 |
| --- | ---: | ---: |
| tst-slct (rr) | 2/0/30 | 3/0/29 |
| hist-slct (rr) | 12/0/20 | 11/0/21 |
| random | 15/0/17 | 15/0/17 |
| zero-shot | 14/0/18 | 16/0/16 |

逐任务对比见 `outputs/lead-method-search/tst-slct-abs/comparison.md` 和 `outputs/lead-method-search/tst-slct-abs/by_task.csv`。
96 条种子级记录见 `outputs/lead-method-search/tst-slct-abs/by_seed.csv`。全部方法的两两胜场见 `outputs/lead-method-search/tst-slct-abs/pairwise_wins.csv`。
<!-- TST-SLCT-ABS END -->
