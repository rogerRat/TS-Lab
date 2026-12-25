# lead-method-search/tst-absplit-grad-align 实验设计

原设计记录于 2026-12-07，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-07 00:58:03。时间均为北京时间。状态为已完成。

## tst-absplit-grad-align 投影梯度诊断

2026-12-07（北京时间）按用户要求建立并启动。目标是检验已见测试折的平均梯度是否比安全历史梯度更接近另一测试折，以及角度差异是否传导到外部源选集。假设通过任务内配对差值及三个重点族与其余任务的分布比较检验。任务为实验 01 冻结的全部 32 项，名单、模型、数据划分和随机种子见新批次的 `protocol.json`。

| 批次 | 工作 | 任务 | 投影种子 | 训练步数 | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| tst-absplit-grad-align | 两折与历史的均值余弦、10% 选集重合度 | 32 | 0 | 0 | 见结果文档 |

- 使用原 Chronos-2 Small 修订 `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a` 的 100 步热身检查点（种子 0），沿用原分位数梯度损失、4096 维投影、梯度批量 8、上下文 1024、预测跨度 64、历史和测试步长 64。全部缓存测试方向来自 `tst-slct-abs`。历史来自实验 01 安全历史窗口，优先复用 `extfut-pilot` 的 8 项缓存，其余 24 项只从冻结权重计算投影梯度。校验参考窗口 ID、顺序和单位范数。A/B 沿用 `tst-absplit-slct` 中将原始测试池按零基偶/奇索引切分的规则，先分折再排除零梯度，逐轨迹检查目标标签不重叠。
- 在 A、B 和 Hist 内分别对每个非零窗口的 L2 单位投影梯度等权取均值，FP64 计算余弦。主指标为 `cos(A,B)`、`cos(Hist,B)` 和前者减后者，也输出 `cos(Hist,A)`、样本数及均值向量范数。历史与测试折的窗口数自然不同，FEV EPF 每项仅 7 个原测试窗。A/B 交错包含相同测试时期的观测，借此测量同段测试的一致性。窗口数和局部梯度噪声都可能影响差值。
- 从原外部候选池 1,430,533 行取 K=143,053，零梯度候选排除。按 FP32 有符号内积给三种均值方向分别取 Top-K，同分按原池行序升序。另复用实验 01 Hist 的 RR 和交叉消融 Fold A/B 的 RR 选集，在同一候选身份上比较。输出 A–B、Hist–B、Hist–A 的交集数、交集/K 与 Jaccard。独立均匀抽取选集的期望交集/K 为 K 除以有效源梯度行数。
- 分组沿用上一批次结果复核的口径。EPF 为 5 项 FEV 电价任务，ENTSO-E 为 3 项 FEV 电网任务，Coastal_T_S 为 4 项 TIME 频率任务。另 20 项为其余任务，包含 TIME 单列的 `time/epf_electricity_price/H`。报告各组、重点家族合计和全体的任务等权均值、中位数、四分位数及余弦差为正的任务数。逐任务并列展示既有三种子均值的 MASE、WQL 与相对 Hist RR 的变化。结果按描述性证据解释，分组与折重合度不识别梯度偏移的成因或微调参数的因果作用。
- 单 GPU AutoDL，复用 Conda 环境 `/root/autodl-tmp/rage/envs/rage-chronos2`，数据访问离线，日志心跳 30 秒。产物写入 `outputs/lead-method-search/tst-absplit-grad-align/`，日志位于 `logs/lead-method-search/tst-absplit-grad-align/`。逐任务持久化历史和质心，重跑时复用，全部 CSV 和 JSON 发布后写入 `.complete`。

```bash
cd /root/TS-Lab-lead
tmux new-session -d -s lead-tst-absplit-grad-align -c /root/TS-Lab-lead 'bash scripts/exp/lead-method-search/run_tst_absplit_grad_align.sh'
```

[共享模型、数据、优化器和评估协议](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/exp.md)。此批次的差异、实际设置和执行命令以本页与产物协议为准。
