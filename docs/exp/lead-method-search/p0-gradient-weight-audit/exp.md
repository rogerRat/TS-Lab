# lead-method-search/p0-gradient-weight-audit 实验设计

北京时间 2026-12-07 创建。复核 [NMS-RR](../p0-temporal-nms-rr/results.md) 的梯度范数及 [P0](../p0-union-controls/results.md) 同外部池的历史采样配比。只使用 CPU，零训练步。

| 分析 | 匹配样本 | 指标 |
| --- | --- | --- |
| 范数全选集分布 | 32 个任务各自的 14,305 窗 NMS-RR 池，种子 0、1、2 的三个 14,305 窗 random 池 | 同一 100 步 warmup 检查点上的未归一化 4,096 维 CountSketch 范数；零值、分位数、完整候选池底部 5% 占比 |
| 投影前原始范数 | 每 NMS-RR 任务均匀不放回抽 4 窗，random 每种子抽 48 窗。抽样种子 0 | 同一冻结 Chronos-2 Small 检查点在 CPU BF16 重算的全参数梯度 L2、原生损失和与缓存代理的偏差；UTC+8 启动和状态见批次结果 |
| 历史配比 | 32 任务 × 原 P0 三种子。比较同一 1% RR 外部池的均匀联合和固定每批 3/32 历史窗 | 实际和名义历史份额；均匀联合相对固定方案的 MASE、WQL，先在任务内等权平均种子，再做分桶 |

范数依照原实验 01 的 Chronos-2 Small 公开修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a，公共候选池 100 步 warmup（训练种子 0），投影种子 0。原始缓存包含投影和源 ID，未保存投影前范数。精确范数通过原生损失反传，先对各 BF16 梯度张量以 FP32 求范数，再对平方和开根。全量投影范数是代理指标，不可视为逐窗精确范数。零投影的窗口保留；相对底部 5% 参照池取全体完整源池的分位点，单列确切零值。历史划分、源窗宽度 1,088、源步长 128、历史步长 64，沿用 NMS-RR 与 P0 原记录。

1% 预算 N_ext=14,305，固定比例为 3/32，均匀联合的历史概率为 N_ref/(N_ref+14,305)。两者的交点在 N_ref≈1,479.83。固定分桶边界取半个、一个及两个交点对应的整数上取整（740、1,480、2,960）。分桶任务等权平均并以任务为单位做 10,000 次描述性自举，种子 0。分桶用于检验历史份额与收益的关系；历史窗数和任务特征可能共同改变，无法单凭分桶确认中介机制。

运行环境 /root/autodl-tmp/rage/envs/rage-chronos2。入口 `scripts/exp/lead-method-search/run_p0_gradient_weight_audit.py`。产物和日志分别在项目的 `outputs/lead-method-search/p0-gradient-weight-audit/` 与 `logs/lead-method-search/p0-gradient-weight-audit/`。CPU 运行显式设置 CUDA_VISIBLE_DEVICES 为空。
