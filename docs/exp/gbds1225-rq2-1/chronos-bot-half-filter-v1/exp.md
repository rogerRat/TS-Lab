# gbds1225-rq2-1/chronos-bot-half-filter-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 01:57:11。状态 运行中。

## 目的

RQ2.1 Q2.1-6 上半区过滤

## 方法与执行

Chronos-2 Small，修订 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a。复用 data-contract-v1 的 1,431,830 窗、历史/测试索引与 18,237/18,237 窗评测。按现有 scores.npz 第 4 行的点 500 Max-Cos 分数、候选行号破同分并升序排，np.array_split 分十分位。每任务前半 715,915 窗中以 NumPy 种子 0 均匀无放回选 14,318；两起点共用选集。32 项种子 0，4 个 GPU 槽。ckpt-500 原地步点 0/1/2/5/10/20/50/1000，ckpt-0 测 1000 步。既有 LoRA r=16、alpha=32、dropout=0，纯 SGD 0.02、有效批 32、微批 8、BF16 autocast，双域报告原生 Loss、MASE、WQL。沿用早期十分位实验的有效候选及抽样种子。执行入口 bot_half_filter.py、train_cells.py、followup_queue.py --batch。bot_half_report.py 在全部单元完成后自动执行。

ckpt-500 的每个步点与同种子 random、bot-filtering、D10、point500 top 1% 及冻结 zero-shot 配对。ckpt-0 对照使用现有 random、bot-filtering、默认双点 LETS Top-1% 与 zero-shot。ckpt-0 缺 D10 及同口径 point500 Top-1% 1,000 步。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq2-1/chronos-bot-half-filter-v1`。
