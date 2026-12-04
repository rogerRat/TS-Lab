# LEAD v0 梯度选数实验

创建日期为 2026-12-04（Asia/Shanghai）。基础协议、六臂、来源审计、优化参数、梯度投影、rolling 切分和三项主对比见 [LEAD 协议](../../lead/lead.md)，执行参数见 [v0 配置](../../../configs/lead/v0.yaml)。当前已完成冒烟，正式运行待确认。

| 批次 | 任务 | 种子 | 预算及范围 | 状态 |
| --- | --- | --- | --- | --- |
| smoke | Finland | 0 | 256 个源窗口，热身和六臂各 2 步，46 个测试窗口 | 完成 |
| formal-seed-0 | Finland、Darwin | 0 | 全源池，热身共享，六臂各 1000 步 | 待确认 |
| formal-seed-1 | Finland、Darwin | 1 | 全源池，热身共享，六臂各 1000 步 | 待确认 |
| formal-seed-2 | Finland、Darwin | 2 | 全源池，热身共享，六臂各 1000 步 | 待确认 |

在 `tsl:/root/TS-Lab-lead` 执行。Conda 环境由现有 Chronos-2 环境克隆至数据盘，已核对 Torch 2.7.1+cu128、Chronos 2.3.2，设备为 RTX 4080。冒烟于服务器本地时间 2026-12-04 16:14:52 启动。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/ts-lab-lead/envs/lead
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python -u scripts/exp/lead-v0-gradient-alignment/run.py --mode smoke
```

正式运行使用相同入口的 `--mode formal`，将结果写入 `outputs/lead/formal/`。使用 tmux 执行。中断后同参数重启，已完成训练、评测和梯度块复用，未完成的训练臂从公开权重重新执行，未完成的评分阶段重算。热身、源梯度和两种参考各自有明确列出的输入。

### linear 候选批次

与 RR 使用同一数据划分、热身、梯度种子、每臂优化预算及评测。只替换 hist 和 oracle 的源窗口筛选规则。启动命令见 [LEAD 协议](../../lead/lead.md#候选机制-linear)。

| 批次 | 任务 | 种子 | 状态 |
| --- | --- | --- | --- |
| smoke-linear | Finland | 0 | 完成 |
| formal-linear-seed-0 | Finland、Darwin | 0 | 待确认 |
| formal-linear-seed-1 | Finland、Darwin | 1 | 待确认 |
| formal-linear-seed-2 | Finland、Darwin | 2 | 待确认 |
