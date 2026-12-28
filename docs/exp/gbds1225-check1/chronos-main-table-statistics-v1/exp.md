# gbds1225-check1/chronos-main-table-statistics-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 02:00:02。状态 已完成阶段统计。

## 目的

QC1-4/QC1-5 三种子配对统计

## 方法与执行

冻结任务分组见 configs/data/dataset_groups.json。EPF 五地区与 TIME EPF 聚合任务（16/18/20/22/23/24）合为一组，TIME 数据的五个 item_id 对应 BE/DE/FR/NP/PJM。其余同源组为 current_velocity、proenfo、Coastal_T_S、ENTSOE、Favorita、solar_with_weather。主表已完成方法按任务与种子配对，百分比差先对三种子平均，按任务或独立组等权并用种子 0 做 10,000 次配对 bootstrap。95% 区间为百分位法，双侧 p 值使用中心化 bootstrap。每模型 × 模式内跨方法对比、ref/tst 两域和 MASE/WQL 共同 Holm 校正，各权重及敏感性分析分开。Loss 仅描述。另测删任务 07、10、23、26 及 ±0.5/1/2% 等效范围。入口 main_table_stats.py。等待 P3 新方法补齐后终审。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-check1/chronos-main-table-statistics-v1`。
