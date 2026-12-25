# LESS-LoRA 切换 BF16 稠密选数

已按用户许可提交 `less-lora-bf16` 并中断旧 FP32 排名队列。保留旧日志与文档。旧选择清单、正式试跑及依赖旧选集的单元在新版获得启动锁后归档到 `outputs/less-lora/fp32-selection-archive`。新版入口先跑任务 06 和 07 的正式预算试跑，再展开其余任务和两阶段训练。小样本 GPU 试跑得到 30 份选择结果；回归测试 3 项通过，包括 BF16 排序并列、RR 前缀补齐、有符号与绝对值以及 Linear 重放。

已按白名单回收 1975 个旧实验模型权重或梯度分片，回收后的可用空间为 168.02 GiB。逐文件清单为 `outputs/less-lora/resources/reclaimed-files-1796701627650533200.jsonl`。旧结果、文档、当前 LESS-LoRA 的热身和梯度缓存均保留。

新版计时定义、共享矩阵回收规则以及小阶段原始数据的保留路径见 `docs/exp/less-lora/bf16-dense.md`。GPU 固定规格继续使用已固化的 `outputs/less-lora/resources/gpu.json`，队列退出时生成资源最终快照。
