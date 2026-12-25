# lead-v0-gradient-alignment/lead-v0-gradient-alignment 实验设计

原设计记录于 2026-12-04，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-04。存档记录 17:14 已写入正式热身记录，17:23:32 启动源梯度工作进程。时间均为北京时间。状态为已完成。

实验代号：`lead-v0-gradient-alignment`。统一批次：`lead-v0-gradient-alignment`。32 个任务、13 个去重设置、1184 条结果均已完成。创建于 2026-12-04，最近更新于 2026-12-06；实际运行时间及历史操作保存在归档证据中。

## 目的与比较

比较历史梯度选数与随机选数，检验真实未来参考信号的价值，并比较 rr、linear 两种选择机制及历史数据与筛选数据联合后训练。两种机制属于同一个实验批次。

模型为公开 Chronos-2 Small，约 2800 万参数。评估包含 TIME 的 17 个任务和 FEV 的 15 个任务，多变量拆为单变量预测，不输入额外协变量。完整任务名单和划分见[任务清单](../tasks.md) 及产物中的 experiment.yaml。

## 数据与边界

固定源池为 src-8192，以 stride=128 构造 1430533 个有效候选窗口。筛选臂选取 floor(N*10%) 个不同窗口。full 从完整候选池有放回抽样，不表示遍历全部窗口。仅排除能明确识别的同源轨迹，不能据此声称全面去重。

输入 1024 点，预测 64 点。参考窗口及滚动测试 stride=64。历史窗口的输入与标签均位于第一次测试目标之前；TIME 额外排除验证段。允许训练与测试输入共享已知历史，不允许使用测试目标；参考池不随滚动测试增加。32 任务共 148479 个历史窗口的边界核查没有发现测试目标重叠。

## 评分与训练

源池热身 100 步，仅用于梯度评分。全参数分位数损失梯度进行 4096 维 CountSketch 投影与归一化，以余弦相似度评分。rr 让参考窗口轮流选择尚未选中的最相似候选；linear 按平均参考相似度全局排序。

各训练臂独立从原始公开权重开始，全参数 AdamW，1000 步，batch=32，micro-batch=8，学习率 1e-5，种子 0、1、2，每次训练累计抽取 32000 个窗口。完整优化器参数和模型 revision 见 experiment.yaml。组合臂对全部历史窗口与筛选源窗口的合并池均匀有放回抽样，不固定混合比例。

方法包括 zero-shot、rand、full、reft、tstt，以及两种机制各自的 hist-slct、tst-slct、reft+hist-slct、reft+tst-slct。共享对照去重后共 13 个设置。tst-slct、reft+tst-slct、tstt 使用真实测试信息。当前固定的是正式后训练步数，尚未统一筛选与训练的总成本。

## 统计与归档

每任务先平均三个种子，再对 32 个任务等权汇总。按 MASE、WQL 分别在 13 个设置中排名；并列取平均名次，严格小于基线才计胜场。MASE 季节尺度固定为 96。工程检查和中断产物不进入主表。

唯一正式产物目录：`outputs/lead-v0-gradient-alignment/`。

- `experiment.yaml`：完整冻结配置、32 个任务定义及统计协议。
- `tables/results_by_seed.csv`：1184 条去重结果。
- `tables/results_by_task.csv`：416 条任务与方法汇总。
- `tables/ranks_by_task.csv`：两种口径共 832 条逐任务排名。
- `tables/rank_and_wins.csv`：两种口径共 26 条总排名与胜场。
- `tasks/01` 至 `tasks/32`：指标、选集和检查点。
- `assets/`：共享热身、源梯度和源池训练产物。
- `provenance/`：字段校验和不可变历史证据容器。

selector-01 对应 rr，selector-02 对应 linear；编号表示选择机制，不表示不同批次。旧名称仅保留在历史证据容器内部。

Conda 环境：`lead-chronos2`。校验及刷新 CSV/配置命令：`python -u scripts/ops/archive_lead.py --check`。统一入口：`python -u scripts/exp/lead-v0-gradient-alignment/formal.py --check`。

本次仅整理命名、路径和归档，不修改训练参数或测量结果。伪未来方法仍待验证。

## 方法和冻结决策

| 方法 | 机制 | 参考或训练池 | 状态 |
| --- | --- | --- | --- |
| zero-shot、rand、full | 共享 | 公开权重直评、10% 随机池、全外部池 | 完成 |
| reft、tstt | 共享 | 历史窗口、测试窗口 | 完成 |
| hist-slct、tst-slct | RR / Linear | 历史或测试参考选外部窗 | 完成 |
| reft+hist-slct、reft+tst-slct | RR / Linear | 历史与对应外部选集联合 | 完成 |

正式运行的配置在 `configs/exp/lead-v0-gradient-alignment/lead-v0-gradient-alignment.yaml`，
冻结快照在 `outputs/lead-v0-gradient-alignment/experiment.yaml`。模型修订
`ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`，BF16，AdamW betas 0.9/0.999，
epsilon 1e-8，权重衰减 0.01，梯度裁剪 1.0，投影和热身种子均为 0。
滚动分位数评估使用 0.1–0.9 分位点，批量 32。辅助指标 MAE 按轨迹等权，
WQL 按标签绝对值总量归一化。选择率、步数和任务边界是已执行的冻结配置。本次仅迁移记录。
