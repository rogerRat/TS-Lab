# gbds1225-t1/moirai-history-grid-v2

2026-12-25 23:59:24 CST 启动，试跑完成。

Moirai 2.0 Small 修订 30f43ff08c8494f4943ae1521e9d4e94a0fbb389。仅用任务 07、23、31 安全历史，逐轨迹按安全历史前 80% 和后 20% 分段。确定性无放回抽取训练 96 窗及留出 48 窗，种子 0。每格独立初始化，16 步、有效批 32、微批 8、BF16 autocast 和 LoRA r=16、alpha=32、dropout 0。SGD 试 0.002 和 0.02，AdamW 试 1e-5 和 1e-4，权重衰减 0。保留 Moirai 模型的原生训练 Loss，检查梯度有限且非零、左填充和原生 9 分位预测输出。

两组目标为 Q/V 与 self_attn 的 Q/K/V/O，后者限定完整注意力层后缀。执行 `HF_HUB_OFFLINE=1 python -u scripts/exp/gbds1225/moirai_pilot.py`。候选超参尚未用于正式主表。

产物目录 `outputs/gbds1225/gbds1225-t1/moirai-history-grid-v2`。
