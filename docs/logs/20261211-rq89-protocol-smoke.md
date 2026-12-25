# RQ8 / RQ9 协议单测与真实模型小样本验证

- 日期：2026-12-11（Asia/Shanghai）。RQ8 与 RQ9 正式批次均未提交，无正式结果。
- 修改：`scripts/exp/less-lora/rq89_protocol.py` 与 `scripts/exp/less-lora/test_rq89_protocol.py`。
- 单测：`/root/autodl-tmp/rage/envs/rage-chronos2/bin/python -m unittest discover -s scripts/exp/less-lora -p test_rq89_protocol.py`，3 项通过。
- 真实验证：任务 07，固定种子 0 抽取 12 个候选窗、取前 8 个历史窗打分。读取现有 ckpt-0/500，计算原始梯度范数和 4096 维投影。两个现有快照在这个样本上的平均余弦为 0.453843；非 RQ8 正式热身检查点，不用于判断早停。
- 从现有 ckpt-500 出发，Linear-Dot 前 4 个候选窗有放回抽样，按有效 batch 32、微批量 8、纯 SGD lr=0.02 做 1 步。各取前 8 个历史和测试窗评估；原生 Loss 分别为 2.589810 → 2.561480、4.757731 → 4.477815。仅验证模型调用链，不推导实验结论。
- 首次单步验证发现现有 `TrainingRecipe` 不接受 `max_grad_norm=None`。复用现有纯 SGD 路径：保留合法的 recipe 数值，`pure_sgd=True` 跳过裁剪，重试成功。
- 资源快照：数据盘剩余约 90 GiB；已有 RQ6 梯度缓存约 44 GiB；单张 RTX 4080 报告显存 32760 MiB，快照时占用为 0。未完成并发压测，也未验证正式运行的峰值磁盘占用。
- 待办：RQ8 实际纯 SGD 热身与审计恢复、终末检查点梯度重投影和完整矩阵；RQ9 全池评分、原始范数补算、2A/2B 正式轨迹和配对汇总；完整非 mock 验证、压力测试和队列提交。现有 RQ6 候选投影分片未保存投影前范数，不能用投影范数替代。
