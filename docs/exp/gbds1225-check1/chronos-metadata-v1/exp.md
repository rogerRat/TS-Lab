# gbds1225-check1/chronos-metadata-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 01:59:59。状态 映射已冻结。

## 目的

T4 数据分组、细粗领域和外部池频率

## 方法与执行

metadata_groups.py 依据候选轨迹清单扫描冻结的窗口计数。细领域逐字复用用户确认的 scripts/exp/less-lora/audit.py DOMAINS，task_domains.py 核对 76 对同领域与 420 对跨领域。electricity-load/electricity-price/wind/solar → energy；water-marine/air-quality → environment；traffic/port → transport；retail 与 finance 直接对应。按用户确认补齐五项来源频率。M4 日/小时与 UTSD 混合领域记 unknown，UTSD 频率也记 unknown，筛选时排除并逐项记录。产物 configs/data/dataset_groups.json、configs/data/task_domains.json、configs/data/src_metadata_map.json。精确包含与重复审查沿用 Check-1 既有批次。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `configs/data`。
