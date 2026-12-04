# 2026-11-27 数据盘清理记录

- 时间：2026-11-27 22:47 CST。
- 范围：远端 /root/autodl-tmp；清理前 550 GiB 总量、372 GiB 已用、179 GiB 可用（68%）。
- 运行状态：清理前未发现 TS-Lab 训练或评估进程，也无 tmux 会话。
- 清理操作：删除 outputs/train、outputs/grad_cache、outputs/selection、outputs/eval 的内容；删除 cache/pip、cache/conda、cache/tmp、cache/huggingface、cache/chrome、cache/torchinductor、cache/triton。
- 保留内容：data 全部、archive 全部、envs 全部、/root/autodl-tmp/pretrained_models、cache/pretrained_models；保留 third_parties 源码依赖和 logs 历史运行记录。
- 清理后：105 GiB 已用、446 GiB 可用（20%），按 df 的取整值约释放 267 GiB。outputs 目录保留为空目录。
- 环境核查：envs 下 8 个目录均有可执行 Python 3.10.22、pip、PyTorch 和 Conda 元数据，属于已安装运行环境，并非安装包缓存；当前无 TS-Lab 任务使用它们。
- 历史结果说明：docs 中原有数值保持历史记录；指向 outputs 的路径及完成标记已不可访问，若需复算须重新运行。archive 中的结果未清理。
