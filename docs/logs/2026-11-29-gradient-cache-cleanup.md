# 2026-11-29 梯度缓存清理

- 检查时间：2026-11-29 18:13（Asia/Shanghai）。
- 范围：远程数据盘 `/root/autodl-tmp/rage/` 下的 `archive/`、`data/`、`outputs/`、`cache/`；涉及已归档的 ChronosTiny、TimerXL、CRB 等实验批次。
- 清理前状态：未发现训练或分析任务；ModelScope 结果上传进程正在运行，其待上传目录未纳入梯度缓存。
- 操作：删除名称为 `grad_cache`、`gradients`、`gradient_cache` 的 60 个缓存目录，以及 5 个独立梯度数组：`gradient_tracks.npy`、`matched_gradients.npz`、`selected_gradients.npz`、`sample_lora.npz`、`sample_head.npz`。没有删除结果表、图、报告、模型权重或 Conda 环境。
- 执行命令：`PYTHONDONTWRITEBYTECODE=1 python -u scripts/temp/cleanup_gradient_caches_20261129.py`（Conda `rage` 环境）。
- 清理结果：数据盘可用空间由 444.95 GiB 增至 485.06 GiB，释放 40.11 GiB；使用率由 20% 降至 12%。复核未发现剩余的同名缓存目录、匹配的梯度数组或失效的归档符号链接。
- 保留的历史结果：已有指标与报告未改变；需要重新执行依赖原始梯度数组的分析时，必须重新生成梯度。
- 运行日志：`logs/gradient-cache-cleanup-20261129.log`；完成标记：`outputs/gradient-cache-cleanup-20261129/.complete`。
- 未解决问题：无。
