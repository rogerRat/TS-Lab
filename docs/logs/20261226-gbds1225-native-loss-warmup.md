# GBDS1225 原生 Loss 口径与独立热身

2026-12-26 00:00 后，远程 /root/TS-Lab-gbds。

- 用户确认训练、梯度、RQ2 损失曲线和所有 Loss 评测用同一模型原生训练 Loss。Chronos-2 原生有 13 个分位点，Moirai 2.0 原生有 9 个。MASE 取 0.5 分位，WQL 取 0.1–0.9。九分位 Chronos Loss 仅保留此前的历史试跑。
- Chronos-2 RQ1.1 原生 Loss 直接调用训练接口完成 32 项双域评测。完整 FP32 与 BF16 CountSketch 的 20k 技术检查完成，均值 Spearman 0.927679，Top-1% 留存率 76.78%。
- T4 候选和下游轨迹精确包含双向均无命中，适用范围为完整轨迹包含；来源归类和统计分组待补。
- Moirai 旧挂载写法命中同名残差块，限定注意力层完整后缀后 8 个只用历史的配置全部通过；先保持正式模型配置待冻结。Moirai 适配器用原生多分位预测计算 WQL，并用观测与 padding mask 表达缺失上下文。
- 纯 SGD 两步热身冒烟通过。随后在 gbds1225-chronos-warmup 中启动独立 6,000 步轨迹。未开启自动巡检。产物和批次设计见 EXP.md 和 RESULTS.md。
