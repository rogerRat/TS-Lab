# lead-method-search/p0-rr-cosine-overlap 实验设计

2026-12-07 创建（北京时间）。实际启动和最终状态见 [结果](results.md)。
2026-12-07 更新为已完成。

## 问题与数据

复核已完成的 [p0-union-controls](../p0-union-controls/exp.md) 中同预算的 1% RR 与 1% random。判断 RR 是否找到了与安全历史梯度同向的外部窗，以及这些窗是否来自少数源轨迹的密集切片。复用实验 01 冻结的 Chronos-2 Small（公开修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a），梯度取公共外部池 warmup 100 步、种子 0 的检查点，投影 4,096 维、投影种子 0。所有操作只读取已有梯度与完成的训练评估记录。候选为已审计的 src-8192，共 1,430,533 窗，上下文 1,024，预测 64，源步长 128，安全历史步长 64。TIME 与 FEV 共 32 项任务，沿用原划分和历史参考 ID。历次数据来源审计依赖元数据，UTSD 中来源标识不完整的轨迹仍有不确定性。

| 对照 | 窗数 | 分组与复用 |
| --- | ---: | --- |
| 1% RR | 14,305 | 每任务保留实验 01 历史有符号 RR 有序选集的前缀，三个训练种子共用 |
| 1% random | 14,305 | 复用 P0 同一 NumPy 不放回抽样函数，种子 0、1、2 分别构池，各池由 32 个任务共享 |
| 完整源池 | 1,430,533 | 对每个任务扫描完整冻结候选，作为同向样本供给的参照 |

## 统计口径

主口径为每个源窗对该任务所有有效历史参考窗的最大有符号余弦。另报告每窗对全部参考的平均余弦、每个 RR 窗对该轮实际投票参考窗的余弦，以及每个任务和选集的全部有效窗对余弦直方图。使用原梯度归一化逻辑，零梯度排除出余弦分母，保留在轨迹和切片统计中并单列计数。0.5 与 0.8 是描述性尾部阈值。报告各任务结果和任务等权汇总，RR 无重复种子计数，random 三种子先在任务内汇总。训练关联仅按 P0 既有指标作解释。

源轨迹按候选 ID 第一列（manifest 轨迹序号）计数，不对轨迹内容去重。主重叠指标是选中源窗中，同轨迹起点恰差 128 且邻窗也被选中的窗占比。一对窗的两个端点分别计入，单窗只计一次。补充统计起点差小于 1,088 的任意重叠占比、重叠对数、选中窗最多的 1 条和 10 条轨迹占比。步差 128 的窗对共享 960/1,088 个时间点，约 88.24%，这个比例与选中窗含重叠邻居的比例是两个量。另逐任务检查最大余弦达到 0.8 的子集自身的轨迹数与重叠。

不新增训练或评测，不读取测试梯度。FP32 CUDA 计算，零新增模型或采样超参数。描述性统计口径及批次名由本次复核设定。

## 执行

环境为 /root/autodl-tmp/rage/envs/rage-chronos2。从 /root/TS-Lab-lead 执行：

`source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/rage/envs/rage-chronos2 && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/exp/lead-method-search/run_p0_rr_cosine_overlap.py`

脚本进度与日志在 `logs/lead-method-search/p0-rr-cosine-overlap/`，统计、逐窗分数、启动信息与完成标记在 `outputs/lead-method-search/p0-rr-cosine-overlap/`。

评分由 tmux 会话 `lead-p0-rr-cosine-overlap` 运行。评分结束后，在同一 Conda 环境运行 `python -u scripts/exp/lead-method-search/report_p0_rr_cosine_overlap.py`，生成任务等权汇总与分布图。
