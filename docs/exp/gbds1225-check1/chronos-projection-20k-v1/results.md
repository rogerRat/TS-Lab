# gbds1225-check1/chronos-projection-20k-v1 结果

已完成。真实候选梯度 20,000 窗，32 个安全历史锚点。原始梯度自内积 53.464848，与 SGD 更新向量的内积 -1.069297。

| 对完整 FP32 排序的比较 | 任务平均 Spearman | 任务平均 Top-1% 留存率 |
| --- | ---: | ---: |
| countsketch_bf16_storage | 0.927679 | 76.78% |
| countsketch_fp32 | 0.927682 | 76.77% |

投影 FP32 与 BF16 存储排名非常接近。相对完整梯度仍约有 23% 的前 1% 窗发生替换。本批次只覆盖 Chronos-2 的初始检查点和每任务一窗，无法推导完整 Max-Cos 主表的排序损失。模型原生 13 分位 Loss，和前置梯度检查一并保留。

产物 `outputs/gbds1225/gbds1225-check1/chronos-projection-20k-v1/grad_proj_audit.json` 与 `score_pairs.npz`。
