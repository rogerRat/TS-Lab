# gbds1225-t1/moirai-history-grid-v1

2026-12-25 23:57:51 CST 启动，部分成功。

Moirai 2.0 Small 修订 30f43ff08c8494f4943ae1521e9d4e94a0fbb389。仅用任务 07、23、31 安全历史，逐轨迹按安全历史前 80% 和后 20% 分段。确定性无放回抽取训练 96 窗及留出 48 窗，种子 0。每格独立初始化，16 步、有效批 32、微批 8、BF16 autocast 和 LoRA r=16、alpha=32、dropout 0。SGD 试 0.002 和 0.02，AdamW 试 1e-5 和 1e-4，权重衰减 0。保留 Moirai 模型的原生训练 Loss，检查梯度有限且非零、左填充和原生 9 分位预测输出。

首轮使用未限定的 out_proj 后缀。命令同 v2，此版本由旧代码运行。

产物目录 `outputs/gbds1225/gbds1225-t1/moirai-history-grid-v1`。
