# RQ10：朴素在线动态梯度选择（`less-lora-v0-dynamic/rq10`）

## 基础信息
- **实验/批次代号**：`less-lora-v0-dynamic/rq10`
- **创建时间**：2026-12-21 18:50
- **最后修改时间**：2026-12-21 18:50
- **当前状态**：运行中（tmux 会话 rq10，3 并行 worker，Pure SGD -> AdamW 连续队列）
- **要回答的问题**：消除静态 LESS 的起点参数错位与多步梯度漂移后，朴素在线动态梯度选择（每步重抽大候选批、当前参数精确打分、零重算更新）在“等总计算预算”与“等 1,000 步实际更新”双口径下能否稳定超越随机（`slct-rand` / `union-rand`）与静态 LESS？

## 模型与训练
- **基座模型**：Chronos-2 Small（修订号 `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`），冻结骨干。
- **LoRA 配置**：Attention（Q/K/V/O）+ MLP 全线性层，$r=16, \alpha=32, \text{dropout}=0$，共 120 个线性权重张量（1,277,952 参数）。
- **优化器队列（连续无人值守）**：先跑 Pure SGD（`lr=0.02, momentum=0, weight_decay=0`，直连 RQ6–RQ9），完成后自动续接 AdamW（`lr=2e-4, betas=(0.9,0.999), weight_decay=0.01, max_grad_norm=1.0`，直连 RQ1）。
- **随机种子**：`0, 1, 2`。
- **运行环境**：Conda `/root/autodl-tmp/ts-lab-gbds/envs/gbds-chronos2`，单卡 RTX 4080（32 GiB）。

## 方法与受控变量矩阵
- **候选侧**：每步从 `src-8192`（1,430,533 窗）重新独立抽样 $N_{\text{src}}=128$，在当前最新参数 $\theta_t$ 上通过 LoRA 前反向 hook 一次算出精确逐样本梯度（FP32，用后即释放，绝不落盘），零重算复用选中样本梯度更新。
- **参考侧**：每 $R \in \{1, 5\}$ 步从 `H_full` 抽取 $N_{\text{ref}} = \min(M_{\text{ref}}, 128)$ 计算归一化纯原始梯度方向 $\bar{g}_{\text{ref}}$ 并缓存至后续 $R-1$ 步，仅作 `source` 打分指南针。
- **变体一（筛选策略，等算力/等批大小 $128 \to 32$）**：`top25`（取前 32）vs `filter_bot25`（去掉后 32，从剩余 96 中无关分数均匀随机抽 32）。
- **变体二（训练混合模式）**：`slct`（纯外部）vs `union`（严禁 `ref` 进 `src` 排序池；按 $14{,}305 : M_{\text{ref}}$ 两扇门混合对齐 `union-rand`；经参考门抽中实际参与更新的 `ref` 样本始终按当前最新参数 $\theta_{t+k}$ 现算最新梯度，与 $R=5$ 打分缓存严格解耦）。

| 变体代号 | 筛选策略 | 混合模式 | 参考刷新间隔 $R$ | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| `dyn-slct-top25-r1` | `top25` | `slct` | 1 | 待启动 |
| `dyn-slct-top25-r5` | `top25` | `slct` | 5 | 待启动 |
| `dyn-slct-bot25-r1` | `filter_bot25` | `slct` | 1 | 待启动 |
| `dyn-slct-bot25-r5` | `filter_bot25` | `slct` | 5 | 待启动 |
| `dyn-union-top25-r1` | `top25` | `union` | 1 | 待启动 |
| `dyn-union-top25-r5` | `top25` | `union` | 5 | 待启动 |
| `dyn-union-bot25-r1` | `filter_bot25` | `union` | 1 | 待启动 |
| `dyn-union-bot25-r5` | `filter_bot25` | `union` | 5 | 待启动 |

## 评估与连续队列
- **双核心节点保存与评测**：仅在①等总计算预算节点（累计前反向窗口数 $\ge 32{,}000$）与②等实际更新步数节点（`step=1000`）保存 adapter 并评测测试集 MASE / WQL 及原生分位数 Loss。
- **连续执行顺序**：优先跑 8 项覆盖四档历史容量的代表任务（`07, 01, 16, 32, 03, 29, 10, 23`），完成后不暂停自动续接剩余 24 项任务直至全 32 任务 × 3 种子收官。
- **脚本路径**：`scripts/exp/less-lora/rq10_dynamic.py`、`scripts/exp/less-lora/rq10_report.py`、`scripts/exp/less-lora/launch_rq10.sh`
- **输出路径**：`outputs/less-lora-v0-dynamic/rq10-{sgd,adamw}/`
