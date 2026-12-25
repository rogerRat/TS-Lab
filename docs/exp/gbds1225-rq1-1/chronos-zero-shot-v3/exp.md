# gbds1225-rq1-1/chronos-zero-shot-v3

2026-12-25 23:56:30 CST 启动，已完成。

直接调用与训练相同的 Chronos-2 Small 原生 13 分位训练 Loss，逐批乘窗数后汇总。配置固定模型修订和 BF16，ref 与 tst 各 18,237 窗，评测批 32。MASE 使用模型中位数 0.5，滞后 96 的安全历史差分分母沿用现有评测。WQL 使用原生头的 0.1 到 0.9 九个分位。无微调。
执行 `python -u scripts/exp/gbds1225/zero_shot.py`。

产物目录 `outputs/gbds1225/gbds1225-rq1-1/chronos-zero-shot-v3`。
