# lead-method-search/extfut-pilot 实验设计

原设计记录于 2026-12-06，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-06 16:01:58，正式续启 16:03:29。时间均为北京时间。状态为已完成。

设计日期 2026-12-06（北京时间）。具体启动时间和状态见[结果](results.md)与操作记录。实验检验在相同正式后训练预算下，使用历史评分的近期变化，能否比实验 01 的历史评分基线选出更有用的外部样本。近期加权、Holt 外推和岭回归外推独立评估。八项先导结束后由用户决定是否扩量。

## 数据、模型和对照

| 项目 | 实施规则 |
| --- | --- |
| 模型 | Chronos-2 Small，修订 `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`，27,934,624 个参数 |
| 共同候选池 | 实验 01 已冻结的 `data/src/shard_dataset/src-8192`，全量 1,430,533 个有效窗口。窗口上下文 1024、目标 64，源步长 128。复用实验 01 的基于元数据的同源审计及逐分片窗口 ID |
| 历史与评估 | TIME 分别排除官方验证区间和正式测试区间；FEV 历史截止在第一次官方预测切点。多变量任务拆为单变量；历史与滚动评测步长 64，规则与[实验 01](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/exp.md)一致 |
| 梯度 | 复用实验 01 在原始分位数损失口径下的 100 步热身检查点与源梯度分片。热身种子 0。统一 4096 维投影，投影种子 0，梯度计算批量 8。每行投影梯度按其 L2 范数归一化，非零阈值为严格大于 0 |
| 选数与合池 | 固定选 `floor(0.10 × 1,430,533) = 143,053` 个有效源窗口。源投影方向为零的窗口无候选资格，保留预算仍使用排除零梯度前的池大小。合并选中的源窗口和全部安全历史窗口，合池后均匀有放回抽样 |
| 正式训练 | 全参数 BF16，初始权重为同一原始预训练检查点。AdamW 1000 步，学习率 1e-5（常数），有效批量 32，微批量 8，32,000 次曝光，betas=(0.9, 0.999)，epsilon=1e-8，权重衰减 0.01，梯度裁剪上限 1.0。先导固定种子 0 |
| 评估 | 从训练完成的检查点执行相同的滚动测试。评估批量 32，分位点 0.1 至 0.9。MASE 对各可缩放轨迹等权，季节尺度 96，零尺度轨迹跳过；WQL 使用评估标签绝对值总量归一化 pinball loss；同时持久化 MAE |
| 对照 | 对每个任务、每种选法，复用实验 01 的 `reft+hist-slct` 种子 0 结果。先导名单来自既有历史与真实测试参考之间的表现差距，定义见[旧设计](../../../logs/20261206-153743-lead-method-search-previous-design.md)。这批任务用于定向诊断 |

固定先导名单按执行顺序为 `fev/015-epf_pjm`、`fev/014-epf_np`、`fev/011-epf_be`、`time/Coastal_T_S/20T`、`fev/012-epf_de`、`fev/008-entsoe_15T`、`time/CPHL/H`、`fev/013-epf_fr`。名单存于 `configs/exp/lead-method-search/lead-method-search-pilot-tasks.yaml`。安全历史与测试之间，`Coastal_T_S/20T` 相隔 1080 个点，`CPHL/H` 相隔 672 个点。

| 批次 | 方法与选法 | 任务与种子 | 运行数 |
| --- | --- | --- | ---: |
| extfut-pilot 下的技术短测 | Holt，RR 和 linear，每组 2 步 | fev/015-epf_pjm，0 | 2 |
| extfut-pilot | 近期加权、Holt、岭回归各配 RR 和 linear | 固定 8 项，0 | 48 |

## 历史评分、时间与缺失

1. 输入为实验 01 的安全窗口索引。读入原文件后按轨迹截去安全截止后的值，跳过测试窗口构造和测试标签有限值检查。评分阶段只接触该截断后的池与划分边界。训练也使用截断后的历史池。每个训练格完成后才构造测试窗口及评估标签。
2. 一条轨迹由数据行与单变量通道确定。历史行以原始轨迹序号、窗口起点排序，窗口时间为目标区间的排他结束位置。以安全历史截止为第 0 步，时间坐标为 `t = (窗口起点 + 1088 − 安全截止) / 64`。第一步预测为 `t=1`，严格保留原 64 点网格。TIME 的官方验证区间不进入评分。
3. 用候选和历史窗口的单位投影梯度内积计算评分。输入窗口缺少有限值时按实验 01 的规则剔除。仍存在的零投影梯度窗口保留 ID、时点和零向量，只在选手列表、拟合观测和有效权重中跳过。过滤造成的时间间隔使用原时间坐标。遇到非有限损失、投影或梯度范数，停止并记录异常。
4. 令 `T` 是轨迹的有限值历史窗口数，包含零梯度窗口。计划测试数 `B = max(0, floor((test_end − test_start − 64) / 64) + 1)`，来自划分长度，测试实际缺失情况不参与。有效历史至少一个且 `B > 0` 时，`M = min(B, max(1, floor(20 × T / 100)))`。只剩一个有效评分时，将它复制到全部 `M` 步。无有效评分或无计划测试窗口的轨迹无法产生虚拟专家。如果整个任务的变体没有专家，报告无结果。

## 三种方案与选数决策

| 变体 | 输入和具体计算 | 参数 |
| --- | --- | --- |
| `recency` | 只使用有效历史专家。令最近有效时间为 `t_last`，每个专家原始权重为 `2^((t−t_last)/8)`，以双精度最小正正规数作数值下限。每条轨迹内缩放权重，使权重和等于该轨迹有效历史专家数，保留历史基线按专家数分配的轨迹份额。 | 半衰期 8 个窗口 |
| `holt` | 只使用外推专家。首个有效评分初始化水平 `l`，趋势 `b=0`。每个缺失时点只推进状态 `l←l+φb`、`b←φb`。有效观测时用 `l_new=αs+(1−α)(l+φb)`、`b_new=β(l_new−l)+(1−β)φb`。从最后有效观测外推到安全截止后的 `1…M` 步，跨 `d` 步的评分为 `l+b×(φ+…+φ^d)`。 | α=0.4，β=0.2，φ=0.9，有效评分数为 2 或 3 时 φ=0.6 |
| `ridge` | 只使用外推专家。按 `0.9^(−t)` 加权拟合 `a+bt`，最小化历史加权平方残差加 `γb²`。截距不受惩罚。以安全截止为时间零点，使用等价的加权中心化闭式解，推算 `a+b×m`。 | 衰减系数 0.9，γ=1，有效评分数为 2 或 3 时 γ=4 |

Holt 与岭为每条轨迹独立生成系数矩阵。双精度系数矩阵先乘有效历史梯度，生成虚拟专家方向，再以 FP32 完成候选打分。虚拟方向保留原幅度，不再归一化。每个候选与虚拟专家的分数在汇总或排名前截到 `[-1, 1]`。两个外推变体的所有虚拟专家等权。按原轨迹序号、预测步数排列，预测步较多的轨迹拥有更多专家。

- **linear** 在任务内归一化全体专家权重并求加权平均。近期加权可以先合成方向再与源梯度相乘。外推先逐专家截断再聚合，使用最多 65,536 个候选、16 个专家的分块。最终按分数降序、候选源池行序升序取固定预算。
- **RR** 在每一轮挑当前专家分数最高的尚未入选窗口。同分时取候选源池行序较早者。等权按专家的原有次序循环。加权时按 `(已获得选票数 + 1) / 专家权重` 最小者轮到，专家并列时按原轨迹、窗口时间次序。开始计算每位专家前 `min(K, max(16, 4 × ceil(K / 专家数)))` 名；前缀被消耗后，在尚未选中的候选中以相同评分分块扩大前缀，最多翻倍且受剩余预算约束。该策略避免保存全评分矩阵，保持与完整排名相同的选数逻辑。评分使用 FP32 最高精度设置，候选向量优先加载到 GPU，显存不足时复用实验 01 的 CPU 路径。
- **汇报** 逐项记录实际 MASE、WQL、实验 01 同种子对照、差异百分比、胜平负和选数秒数。差异为 `100 × (新值 / 对照值 − 1)`，对照为零时仅计算胜平负。方法汇总等权平均有可用对照的任务差异。任务历史求梯度、专家构造和选择耗时分别记录。没有自动扩量门槛。

## 运行与恢复

使用远程 AutoDL 的 `/root/autodl-tmp/rage/envs/rage-chronos2`。脚本入口 `scripts/exp/lead-method-search/run_lead_method_search_pipeline.py`，方法实现 `extfut.py`，参数 `configs/exp/lead-method-search/extfut-default.yaml`。单 GPU 上先顺序准备各任务历史和选集，在启动训练队列前同步并释放选数阶段的空闲 CUDA 缓存。训练进程从共享队列按清单顺序领取下一个训练格，进程数只影响执行调度。命令行通用默认值为 3。本批次当前主机采用实测最快的 12 个训练进程与私有 CUDA MPS 实例。父进程中断时，现有进程管理器通知并等待子进程退出。

```bash
cd /root/TS-Lab-lead
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --preflight
python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --smoke --variant holt
python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --pilot
python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --summary
```

长任务用 tmux。复用项目统一日志器，日志包含北京时间、入口、阶段和消息。默认 30 秒无新日志时输出心跳，可用 `--heartbeat-seconds` 调整。先导和短测目录分开，产物统一落在 `outputs/lead-method-search/extfut-pilot/`，程序日志落在 `logs/lead-method-search/extfut-pilot/`。预检逐分片核对窗口 ID、投影种子、热身检查点路径和冻结的候选清单。同时核对历史窗口安全边界和参考梯度有效行 ID。配置、任务和种子写入 `protocol.json`，续跑时逐字段校验。历史梯度存 `history/ids.npy`、`directions.npy`、`valid.npy`；每一种方案写 `experts.json`，每个选法写候选行号、窗口 ID 和 `selection.json`；各训练格写训练记录、检查点、评估指标和 `.complete`。以相同命令续跑时跳过已完成阶段。技术短测的 2 步指标独立保存，先导汇总仅纳入 1000 步训练。


### 2026-12-06 并发标定与续跑

先导首次正式准备在首项 TIME 任务写 `experts.json` 时中止。该轨迹按历史长度外推时，20% 分支返回了 NumPy 整数。诊断写 JSON 前将边界和派生计数统一转换为 Python 整数，保留原步数和时间坐标。续跑复用已完成的 18 个选集与对应历史梯度，短测与正式预算继续分开。

标定使用 `fev/015-epf_pjm` 已选的 Holt/RR 联合池，每个进程执行 75 个训练步。所有运行沿用正式训练的优化器、微批量与种子。训练吞吐为总训练步数除以最慢进程的训练循环时间；全程吞吐同时计入启动和持久化。GPU 利用率是显存占用超过 2048 MiB 的 500 毫秒样本均值。以训练吞吐和全程吞吐共同判断并发。

| 模式 | 进程数 | 训练步/秒 | 全程步/秒 | 平均 GPU 利用率 | 峰值显存（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 CUDA | 3 | 13.48 | 8.78 | 95.0% | 2143 |
| 普通 CUDA | 6 | 24.15 | 15.99 | 92.8% | 4282 |
| 普通 CUDA | 9 | 33.57 | 22.40 | 92.8% | 6422 |
| 普通 CUDA | 12 | 35.58 | 24.85 | 95.0% | 8563 |
| 普通 CUDA | 16 | 32.15 | 22.78 | 83.4% | 11416 |
| CUDA MPS | 9 | 35.66 | 23.57 | 65.6% | 6416 |
| CUDA MPS | 12 | 46.84 | 30.85 | 71.3% | 8544 |

标定报告在 `outputs/lead-method-search/extfut-pilot/concurrency-calibration/`，GPU 采样在 `logs/lead-method-search/extfut-pilot/calibration/`。12 个 MPS 进程的训练吞吐约为原 3 进程的 3.47 倍。当前 tmux 会话为 `extfut-pilot`。在本机恢复相同运行模式时，确认原会话已退出后执行：

```bash
tmux new-session -d -s extfut-pilot -c /root/TS-Lab-lead 'bash scripts/temp/extfut_mps_resume.sh'
```

启动脚本使用批次专属的 MPS socket 与日志目录，进程退出时关闭该 MPS 实例。设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，在 `rage-chronos2` 环境下调用 `--pilot --workers 12`。

### 八任务三种子扩展

按用户确认，在同一批次继续使用原有 8 项任务和 6 个组合。种子 0 的 48 项结果及所有选集原样复用，补跑种子 1 和 2 的 96 项。每项仍执行 1000 个训练步。沿用 12 个动态调度进程和批次专属 CUDA MPS 会话。

完成后先对每个任务的三个种子取均值，再与实验 01 的 13 个设置共同排名，按同任务均值严格低于 random 和 zero-shot 计算胜场。原种子 0 总表作为先导记录保留。三种子进度及汇总见 `outputs/lead-method-search/extfut-pilot/three-seed/` 与[先导结果](results.md)。该目录的 `.complete` 标记 144 项全部评估完成。新增命令为 `python -u scripts/exp/lead-method-search/run_lead_method_search_pipeline.py --expand-seeds --workers 12`。
