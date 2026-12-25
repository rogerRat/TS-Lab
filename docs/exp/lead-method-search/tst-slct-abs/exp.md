# lead-method-search/tst-slct-abs 实验设计

原设计记录于 2026-12-06，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-06 18:40。时间均为北京时间。状态为已完成。

## tst-slct-abs 诊断消融

2026-12-06 18:40（北京时间）经用户确认补算测试参考梯度，并提交正式批次。实验检验去掉内积符号后，测试参考选数的收益能否保留。以同任务、同种子的 `tst-slct (rr)` 为主要配对对照，并比较 `hist-slct (rr)`、`random` 和 `zero-shot`。这项分析检验符号的作用，绝对内积度量与单个参考梯度方向的无符号对齐。

| 批次 | 方法 | 选法 | 任务 | 种子 | 计划 |
| --- | --- | --- | --- | --- | --- | ---: |
| tst-slct-abs | tst-slct-abs | rr | 实验 01 冻结的 32 项，见 `outputs/lead-v0-gradient-alignment/run.json` | 0、1、2 | 96 |

- 源池、窗口和划分读取实验 01 冻结配置与数据审计。候选池含 1,430,533 个有效窗口，使用 `assets/source_sketches/` 的现有投影梯度分片并按原流程归一化。每个任务选 143,053 个源窗口（10%），排除零梯度候选后按原池顺序处理并列。
- 原方法仅持久化测试参考窗口 ID。用原 100 步热身检查点、原测试窗口、原梯度损失及批量 8 补算参考梯度，使用相同的 4096 维投影、投影种子 0 与 L2 归一化。逐任务核对非零参考窗口 ID、顺序及单位范数。参考梯度仅在新批次存档。
- 唯一方法改动是在原 RR 每个参考对候选打分后、屏蔽无效行和排序前取绝对值。每位参考依原序循环从未入选候选中取最高分，候选池原行序打破并列。训练只使用选出的源窗口，均匀有放回抽样。
- 正式训练沿用实验 01 的 Chronos-2 Small（`ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`）原始预训练权重、全参数 BF16、AdamW 常数学习率 1e-5、1000 步、有效批量 32、微批量 8、betas (0.9, 0.999)、epsilon 1e-8、权重衰减 0.01、梯度裁剪 1.0。沿用 1024 上下文、64 预测步长、批量 32 的滚动评测及 0.1 至 0.9 分位点。MASE 季节尺度 96，零尺度轨迹跳过。WQL 使用评估标签绝对值总量归一化。
- 每任务先对训练方法的三种子取均值，再对五个方法分别按 MASE 和 WQL 升序计算名次。并列取平均名次，32 任务等权。逐任务严格低于对照计胜，保存胜、平、负。zero-shot 使用原评估值。各方法的最佳任务数与两两胜平负分别记录。
- 使用 `/root/autodl-tmp/rage/envs/rage-chronos2`、单 GPU、12 个训练进程与批次专属 CUDA MPS，RR 排序线程数 8。沿用 extfut 标定的并发设置，选数可按任务续跑，训练和评测可按种子续跑。汇总仅在 96 项齐全时发布。

```bash
tmux new-session -d -s lead-tst-slct-abs -c /root/TS-Lab-lead 'bash scripts/exp/lead-method-search/run_tst_slct_abs.sh --workers 12 --rank-workers 8'
```

入口为 `scripts/exp/lead-method-search/run_tst_slct_abs.py`。配置快照、参考梯度、选集、各格结果与汇总见 `outputs/lead-method-search/tst-slct-abs/`，日志见 `logs/lead-method-search/tst-slct-abs/`。批次根目录的 `.complete` 表示所有训练评测和汇总完成。

[共享模型、数据、优化器和评估协议](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/exp.md)。此批次的差异、实际设置和执行命令以本页与产物协议为准。
