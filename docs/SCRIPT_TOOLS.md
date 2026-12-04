# 脚本复用与迁移说明

## 通用入口

新实验优先使用 `scripts/tools` 中的配置驱动入口：

- `warmup.py`：短程训练检查，指定模型、预处理窗口数据和训练参数。
- `grad_cache.py`：对带 `windows` 和 `window_ids` 的 NPZ 计算并缓存投影梯度。
- `select.py`：在统一的分片 NPZ 数据格式上运行 `uni`、`ads` 或 `crb`。
- `train.py`：对窗口 NPZ 执行完整训练并导出模型；LoRA 从配置启用。
- `eval.py`：复用统一评估入口，支持 FEV、TIME、Quito。
- `replay.py`：只读回放已缓存的投影梯度，比较锚点布局或重建规则；不计算梯度。
- `run.py`：按实验清单串联多个阶段；阶段之间以子进程运行，失败即停止。
- `assets.py`：已有数据获取、加载、去重、预训练模型准备和梯度资源入口。

配置示例见 `configs/tools/README.md`。阶段工具读取 YAML；`--set section.field=value` 可覆盖已有配置或添加可选字段。输出写入 `outputs/`，运行日志写入 `logs/tools/`；成功阶段写入 `.complete`。

选择器输入使用 NPZ，其中 `values` 是一维拼接序列，`offsets` 是从 0 开始的分片边界，`fragment_ids` 和 `entity_ids` 可选。分片之间不会跨界生成窗口。CRB 输出参考分片对候选块的 top-score 矩阵；ADS 输出算法内部的 score-matrix 汇总。均匀抽样不产生分数矩阵。
