# lead-method-search/tst-absplit-slct 实验设计

原设计记录于 2026-12-06，本批次文档整理于 2026-12-07 13:56:55。实际启动于 2026-12-06 19:19。时间均为北京时间。状态为已完成。

## tst-absplit-slct 测试窗口交叉消融

2026-12-06（北京时间）建立诊断批次。检验在选数和评测使用互不重叠的测试目标时，原测试参考选数相对历史参考选数的收益能保留多少。对照统一使用实验 01 实际指标。

| 批次 | 方法 | 选法 | 任务 | 种子 | 计划 |
| --- | --- | --- | --- | --- | ---: |
| tst-absplit-slct | tst-absplit-slct | rr | 实验 01 冻结的 32 项 | 0、1、2 | 192 次微调，合并为 96 项任务-种子结果 |

- 原始测试池零基偶数索引为 A，奇数索引为 B。先拆全部测试窗口，再从每折取原先缓存的非零梯度，并保持该折窗口原序。逐轨迹检查预测标签区间之间无重叠。测试窗口少于两个时记录并跳过。历史和测试数据、尺度以及分割读取实验 01 冻结配置。
- 复用源梯度分片和同一检查点产生的 4096 维测试单位梯度 `outputs/lead-method-search/tst-slct-abs/runs/*/test_reference.npz`，缓存参考 ID 逐行与实验 01 的签名 RR 窗口记录比对。候选仍为 1,430,533 个原候选窗口，预算 143,053（10%）。两折分别使用原带符号内积和 RR，同分按候选池原序，训练仅使用选中的源窗口。
- 每任务每个种子从原 Chronos-2 Small 预训练权重独立训练两次。全参数 BF16、AdamW、1000 步、常数 lr=1e-5、有效批量 32、微批量 8、betas (0.9, 0.999)、epsilon 1e-8、权重衰减 0.01、梯度裁剪 1.0。A 选数模型只预测 B 窗口，B 选数模型只预测 A 窗口。按原窗口位置拼回预测，再调用共用聚合器计算 MASE（季节尺度 96）与 WQL。
- 各任务先对种子 0、1、2 取均值，五种方法在每个任务和指标内排序，并列用平均名次。任务等权平均名次，胜场按原始指标严格低于对照统计。与历史参考比较时，以各任务历史参考分数归一化，将原总收益拆为交叉评测保留收益和原方法额外收益，等权汇总后除以正的原总收益计算份额。份额不截断。该拆解同时受参考窗口数量减半影响，两折输入上下文也可以重叠。
- 使用 extfut 标定的 Conda 环境 `/root/autodl-tmp/rage/envs/rage-chronos2`、12 路 CUDA MPS 和 8 个 RR 排序线程。通过上一批次运行锁等待 GPU，释放后自动执行。完成选数后，任务-种子按测试窗口数从多到少进入共享队列，先完成最重评估的调度，空闲训练进程立即领取下一组。每折检查点、配对指标和选集沿用完成标记续跑。

```bash
tmux new-session -d -s lead-tst-absplit-slct -c /root/TS-Lab-lead 'bash scripts/exp/lead-method-search/run_tst_absplit_slct.sh --workers 12 --rank-workers 8'
```

唯一批次产物目录为 `outputs/lead-method-search/tst-absplit-slct/`，日志位于 `logs/lead-method-search/tst-absplit-slct/`。正式批次全量完成后统一发布对比与拆解表。

2026-12-06 阻塞复核后，`tst-absplit-slct` 启动器新增批次专属启动锁，重复提交在启动 MPS 之前退出。前序运行锁从 GPU 交接持续持有到启动器结束，避免前序批次重启时争用 GPU。交接过程写入 `logs/lead-method-search/tst-absplit-slct/queue.log`。

[共享模型、数据、优化器和评估协议](../../lead-v0-gradient-alignment/lead-v0-gradient-alignment/exp.md)。此批次的差异、实际设置和执行命令以本页与产物协议为准。
