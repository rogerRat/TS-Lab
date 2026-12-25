# 2026-12-11：RQ8/RQ9 验证、资源压测与队列
远程 `tsl:/root/TS-Lab-lead`。队列名 `rq89`，正式启动时间以队列首条热身日志为准。提交后不设置巡检、不轮询、不关机。

- 单测：`python -m pytest -q scripts/exp/less-lora`，11 项通过；验证使用 rage-chronos2 Conda 环境。
- RQ8：真实两步暖身、两点投影、所有选择类型、单个下游单元和真实预测评估；归档 ckpt-0 初始化复测通过。正式 22 组矩阵未跑完。
- RQ9：在真实任务 07 的四种评分方案中扫描各 1,430,533 窗，实际重算原始范数并跑通 14 个单元和配对汇总。另在 step 2 注入中断，验证从 step 1 恢复的完整 Loss 与不中断记录一致。
- 压测：真实 ckpt-100、768 窗、投影批量 8，1/2/4 路用时 22.70/20.21/15.72 秒；4 路峰值 GPU 利用率 100%、显存 2200 MiB。真实训练 4 路完成 12×8 步，5.39 步/秒（含进程启动与评估）。样本的峰值不等于长队列的平均利用率。
- 磁盘：AutoDL 数据盘约 167 GiB 可用，RQ8 两份完整候选 FP32 投影原始数据约 43.7 GiB；每次写新检查点缓存前按待生成分片核算加 12 GiB 预留。RQ9 复用 RQ6 投影，只补原始范数标量和保存选中分数；不生成全池稠密打分矩阵。完成单元淘汰滚动权重或训练适配器，保留曲线、原始结果和审计记录。
- 队列：4 路 GPU worker，RQ8 → RQ9 串行，复用 LESS-LoRA 全局 GPU 锁；失败即停，修复后重跑同一命令，按检查点、分片和完成标记继续。不需要上传 ModelScope。
- 提交命令：`tmux new-session -d -s rq89 "cd /root/TS-Lab-lead && bash scripts/exp/less-lora/launch_rq89.sh >>logs/rq89-queue.log 2>&1"`。监控：`tail -f logs/rq89-queue.log` 与 `nvidia-smi`。
