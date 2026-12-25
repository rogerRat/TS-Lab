# less-lora-v0/hist-uniform-n

## 问题与假设

检验全量安全历史的选数收益分别和参考窗数量、覆盖跨度有怎样的关系。在保持参考窗数量与近期历史一致的条件下，把抽样范围扩展至完整安全历史。分别与同任务、同种子的等量近期历史和全量历史配对。

## 实验配置

| 方法 | 参考窗 | 外部训练数据 | 规模 | 状态 |
| --- | --- | --- | --- | --- |
| `s2-hist-uniform-n` | 每任务在完整安全历史内严格抽取 `floor(Test 窗数 / 2)` 个互异窗口 | 双检查点 RR-Cos 选出的 14,305 个外部窗，纯外部训练 | 32 项任务 × 3 种子 = 96 个单元 | 已完成 |
| 等量近期历史 | 复用 `s2-hist-recent-n` | 同预算纯外部训练 | 同任务、同种子 | 复用 |
| 全量历史 | 复用 `s1-slct-hist-rr-cos` | 同预算纯外部训练 | 同任务、同种子 | 复用 |

按阶段 2 的安全截断距离降序稳定排序。若安全历史共有 M 窗，分段边界为 `floor(i*M/n)`，每个非空区间均匀抽一窗。使用 NumPy PCG64，种子序列由抽样种子 0 与任务编号组成，选集在 3 个训练种子间共享。每个安全历史窗都有被抽中的机会。参考窗仅来自安全历史，测试侧仅提供窗数和最终指标。

沿用 `bf16-dense-adam-sgd-v0`。复用仍存在的历史余弦数组，缺失时使用候选 Adam 更新投影和历史 SGD 投影重算所抽参考行。两个检查点为第 100、500 步，权重均为 0.5，先按原口径合并并量化为 BF16，再重放 RR-Cos，分数并列优先使用原候选行号较小者。每任务严格检验有效参考窗数、训练预算与选中候选身份。

## 冻结训练与评测

沿用 [主批次设计](../adam-sgd/exp.md) 的 Chronos-2 Small，公开权重版本 `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`。TIME 17 项、FEV 15 项，单变量输入 1,024 步、预测长度与测试滚动步长 64。外部池为 `src-8192`，共 1,430,533 窗。训练从原始公开权重初始化 LoRA，覆盖 Attention Q/K/V/O 与 MLP 线性层，rank 16、alpha 32、dropout 0。固定学习率 2e-4，BF16，AdamW，1,000 步，有效 batch 32，微批量 8，betas (0.9, 0.999)，eps 1e-8，权重衰减 0.01，梯度裁剪 1.0，有放回采样，训练种子 0、1、2。复用 AutoDL Conda 环境 `/root/autodl-tmp/rage/envs/rage-chronos2`、主批次 GPU 独占期 worker 数与 CUDA MPS。

评测使用完整 Test，MASE 周期尺度 96。对 MASE、WQL 分别计算每任务每种子的 `新方法 / 对照 - 1`，先在任务内跨种子取均值，再对任务等权。沿用 10,000 次任务级 Bootstrap 和 95% 区间，胜、平、负按任务均值的负、零、正统计。等效由用户人工判断。

## 执行与产物

- 配置 `configs/exp/less-lora/followups.json`。
- 队列作业 1，命令 `bash scripts/exp/less-lora/launch.sh followup hist-uniform-n`，需获得主批次锁并验证主批次 `.complete`。
- 结果 `outputs/less-lora-v0/followups/hist-uniform-n/paired.json`，同目录保留选数清单、运行合同、逐单元指标和 `.complete`。
- 日志 `logs/less-lora-v0/hist-uniform-n/`，队列日志 `logs/less-lora-v0/followup-queue/1/`。

文档创建及最后记录时间 2026-12-09T14:34:54+08:00。实际启动时间 2026-12-09T17:21:02+08:00。

最后更新 2026-12-09T19:12:30+08:00。
