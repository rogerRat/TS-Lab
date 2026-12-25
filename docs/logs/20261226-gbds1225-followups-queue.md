# GBDS1225 后续队列

2026-12-26 00:09–00:17 CST，远程 /root/TS-Lab-gbds。

- 此前并行运行的三个普通随机种子和一个整窗去重随机种子完成各自的 1,000 步与 32 项双域评测。指标回填各批次文档。
- 新计划共 1,580 个单元，计划文件 outputs/gbds1225/gbds1225-queue/chronos-followups-v1/plan.json，状态同目录 status.json。长期会话 gbds1225-followups。
- RQ1 的全池、refT、union-rand 和曝光匹配对照可先运行。双检查点打分待主缓存完成，单任务打分的完成标记可直接放行该任务 LETS/Linear 训练。首次派发后三个全池种子以及随机原地曲线开始执行。
- RQ2.1 加入十分位、Top/随机和低分剔除逐步曲线。RQ2.3 加入 ckpt-0 缓存、排名审计和四格对照。RQ3.4 加入 LETS 整窗去重和轨迹配额随机。
- 首次启动发生旧窗口模块导入顺序错误。队列失败记录保留为 attempts-import-recovery-*.json，修复 train_cells.py 导入顺序，00:16:55 恢复派发。同一会话外的热身和梯度缓存继续运行。
- GPU 小例通过 Max-Cos、Linear-Cos、Linear-Dot、单检查点及配额去重比较；一步模型冒烟通过逐步 ref/tst 和轨迹保存。
- 尚未登记外部方法 T3、RR、RQ1.3 历史验证早停、RQ2.1 错误参考及 RQ2.2 单步重算、剩余 RQ3、Moirai 正式训练和长热身选数主表。机内队列仅检查作业依赖，未启用新的自动巡检。
