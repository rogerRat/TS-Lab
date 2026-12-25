# LESS-LoRA v0 追加批次入队

在 `ssh tsl` 的 `/root/TS-Lab-lead` 使用项目队列登记作业 1 `less-lora-v0/hist-uniform-n` 和作业 2 `less-lora-v0/hist-block-cos`。数据库为 `outputs/less-lora-v0/followup-queue.sqlite`，队列工作进程位于 tmux 会话 `less-lora-v0-followups`。作业 1 已领取并等待主批次启动锁，作业 2 等待作业 1。主批次尚未写入完成标记。两项新实验均未开始选数或微调。

新增运行入口 `scripts/exp/less-lora/followup.py` 和配置 `configs/exp/less-lora/followups.json`，复用 `launch.sh` 的锁与 MPS。验证 Python 编译、Shell 语法和 32 项任务严格等量抽样与双检查点有效参考行。实际候选池的 B=16 和 B=32 分别产生 87,635 和 43,951 个块，均完整覆盖 1,430,533 个窗口且没有重复成员。设计与结果路径已登记到全局索引。待获得正式训练产物后，按阶段 1/2 口径汇报两项指标的配对相对差均值、95% Bootstrap 区间及胜、平、负任务数。

核查时间 2026-12-09T14:35:23+08:00。
