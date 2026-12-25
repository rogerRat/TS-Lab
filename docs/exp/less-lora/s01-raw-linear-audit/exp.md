# less-lora/s01-raw-linear-audit

## 问题与范围

量化 Adam 历史矩是否解释已观察到的跨任务均值方向相似和 Linear-Cos 选集同质化。只跑几何与选数审计，无新增微调。使用现有 Chronos-2 Small LoRA 标定、热身检查点 100/500、32 项正式任务、原安全历史与测试窗口、1,430,533 候选、14,305 窗预算及冻结的 4,096 维 CountSketch。原始梯度是在匹配的热身检查点，对同一逐窗训练损失直接求 LoRA 参数梯度并投影，从候选原始数据重新计算。

## 设计

| 配置 | 候选 | 参考 | 用途 |
| --- | --- | --- | --- |
| `adam-adam` | Adam 自适应方向 | Adam 自适应方向 | 统一精度的对照 |
| `adam-raw` | Adam 自适应方向 | 原始损失梯度 | 与原版 LESS 的候选/参考变换对齐 |
| `raw-raw` | 原始损失梯度 | 原始损失梯度 | 检验去掉两侧历史矩后的变化 |

已缓存的 Adam 量是负位移，对比前反号至正预条件方向。三臂共用 FP32 平均窗余弦，每个检查点先将逐窗参考方向单位化并求均值，再与单位候选方向打分，双检查点等权。最后按候选行号打破并列，预算固定。相对于正式 BF16 稠密重放，另计算同任务 FP32 Adam/Adam 与原 BF16 选集的交集比例，用于量化精度改动。原版 LESS 的候选与参考特征用法参见其论文与实现；本实验保留时序窗、热身轨迹、投影和预算。 [LESS 论文](https://proceedings.mlr.press/v235/xia24c.html) [官方匹配代码](https://github.com/princeton-nlp/LESS/blob/main/less/data_selection/matching.py)

几何审计对历史、测试及合并轨迹报告原幅均值余弦和逐窗单位化均值余弦，共 496 个无序跨任务对。选集重合率为共同入选窗数除以 14,305。分历史和测试参考，保留任务对、百分位、覆盖并集和所有任务共同入选数量。

## 运行和产物

先用两个工作进程与主队列并行提取参考梯度，输出均值余弦，复用原 Adam 候选完成 Adam/Adam 和 Adam/Raw。Raw/Raw 的全池原始候选投影在主队列释放 GPU 锁后用四进程运行。候选原始梯度按块处理，只保存每候选的参考集聚合分数、行 ID 和计时。两个阶段共用正式 GPU、数据盘与冻结输入，输出写在 `outputs/less-lora/s01-raw-linear-audit/`。可用 `bash scripts/exp/less-lora/launch.sh raw-early` 和 `bash scripts/exp/less-lora/launch.sh raw-audit` 分段续跑。
