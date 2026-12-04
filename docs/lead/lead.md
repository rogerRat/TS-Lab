# LEAD v0：安全历史梯度选数

实验代号为 `lead-v0-gradient-alignment`。比较两个主问题：同预算下 `hist` 是否优于 `rand`，以及 `oracle` 是否同时优于 `hist` 和 `rand`。负的配对 MASE 差表示前者更好。Oracle 使用真实测试标签，结论限于测试知情对照。

## 数据和窗口

- 固定源数据为 `data/src/shard_dataset/src-8192`。按轨迹序号和零基起点标识窗口，严格取 stride 128 的网格。窗口固定为 1024 个上下文点和 64 个标签点，不跨轨迹，不补齐或插补。元数据核对后共有 1,430,533 个有限候选，再从公共池排除明确匹配任一任务来源的轨迹。保留来源无法完全追溯的轨迹，包括 UTSD 合集，并记录不确定性。
- TIME 快照为 `83e3d0b3be28d11c7182bffcc1892d19b36c4da1`，任务为 `Finland_Traffic/15T` 和 `Water_Quality_Darwin/15T`。两者原生 validation/test 长度分别为 2880/2976、1440/1440。安全历史从 validation 起点向前以 stride 64 枚举完整窗口，不使用 validation 段。测试从原生 test 起点向后 stride 64 执行 rolling，每个窗口用当时可见的此前 1024 点预测随后 64 点。不补齐尾段，跳过含非有限值的窗口。当前快照的安全历史/测试窗口数分别为 441/46 和 7416/924。按任务独立选数、训练和评估。FEV 和 Quito 留待后续。
- `hist/reft` 使用同一完整安全历史集合，`oracle/tstt` 使用同一完整测试窗口集合。测试结果只用于汇报。测试标签进入训练链路的两条例外是 oracle 的参考梯度和 tstt 的直接训练，均标为测试知情对照。

| 臂 | 正式训练候选池 |
| --- | --- |
| rand | 公共源池均匀无放回选 floor(10% × N)，各种子分别抽取 |
| full | 公共源池全体 |
| hist | 安全历史参考窗口轮询选取 floor(10% × N) |
| oracle | 真实测试参考窗口轮询选取 floor(10% × N) |
| reft | 安全历史全体合法窗口 |
| tstt | 真实测试全体合法窗口 |

## 模型、优化与评分

- 模型为公开 `autogluon/chronos-2-small`，revision `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`，27,934,624 参数。热身从该权重在公共源池均匀有放回训练 100 步，种子 0。热身检查点供所有梯度计算共用。
- 对冻结热身权重的每个窗口计算原生分位数损失的全参数梯度。源和参考共用 4096 维 CountSketch，投影种子 0。逐行 L2 归一化。按 Arrow 文件顺序、序列顺序、通道顺序、窗口时间先后固定参考次序。以单个参考窗口为查询，按余弦分数选择其最高分且尚未被全局选过的源窗口。一个参考窗口选一个，按顺序从头循环，直到恰好取得 floor(10% × N) 个不同源窗口。并列按源窗口 ID 升序。零范数参考跳过并计数，零范数源不参加筛选。非有限梯度、没有有效参考或有效源不足预算时终止对应评分阶段。每个参考仅保留排名前 K，已经选取的窗口数始终小于 K，因此不影响轮询的精确性。
- 六臂分别重新加载公开权重，种子 0、1、2，每臂 1000 optimizer steps，batch 32，micro-batch 8，四次累积，总计 32,000 slots。在各自池中均匀有放回。热身与正式训练都用全参数 AdamW，恒定 LR 1e-5，weight decay 0.01，betas (0.9, 0.999)，eps 1e-8，裁剪 1.0。rand 和 full 检查点可跨任务复用。full 所有窗口均有抽取资格，报告实际覆盖。
- 参数、梯度、AdamW moments 和推理用 BF16。输入、投影累加、投影存储及评分用 FP32。最终指标用 FP64。MASE 使用安全历史有限的季节差分（周期 96）作为每序列尺度，再等权平均有效序列。报告 MAE、WQL、窗口数、有效尺度数和抽样覆盖。三项配对差为 hist−rand、oracle−hist、oracle−rand，逐任务逐种子报告，附均值和样本标准差。oracle 同时优于两臂须分别检视其两项差。

## 执行与验收

从 dev 的 14dc1dc 创建 lead，在独立 Conda lead 环境复用 Chronos-2 代码。实验入口和配置分别在 `scripts/exp/lead-v0-gradient-alignment/` 与 `configs/lead/`。数据、日志、输出走项目标准路径和 AutoDL 数据盘。源 sketch 分块生成和恢复，块记录窗口顺序、源数据契约、权重身份和投影配置，完成标记原子发布。

冒烟使用 Finland、均匀分布的 256 个源窗口、种子 0，热身和六臂分别训练两步，完整执行 rolling 评测。另用 1024 个独立源窗口测梯度吞吐与全量 ETA。正式运行状态初始为待确认，冒烟结果不用于评价假设。

## 候选机制 linear

用 `--selector linear` 为 hist 和 oracle 启用平均余弦全局 top-K。默认值 `rr` 沿用逐参考窗口轮询。两种机制均从同一源候选池选取 `floor(0.1 × N)` 个不同窗口，训练预算、采样方式和评测保持一致。

对每个非零 reference sketch 先做 L2 归一化，再求单位向量的等权平均。每个非零 source sketch 做 L2 归一化后与该均值点积。均值向量保留原范数。分数等于显式计算各 reference 与该 source 的余弦后取均值，FP32 下近并列分数可受舍入影响。同分按源窗口 ID 升序。全局 top-K 和逐参考轮询可以产生不同选集。源梯度分块读取，计算每个源窗口的单个分数，无需构造 reference × source 矩阵或存储逐参考排名。

```bash
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python -u scripts/exp/lead-v0-gradient-alignment/run.py --mode smoke --selector linear
```

两种 selector 在同一个 mode 下共享热身与源梯度缓存，并要求配置完全一致。linear 的选集、正式训练检查点和指标分别保存在 `outputs/lead/smoke-linear/` 或 `outputs/lead/formal-linear/`。同一 mode 下两个 selector 串行运行。正式运行将 `--mode smoke` 改为 `--mode formal`。
