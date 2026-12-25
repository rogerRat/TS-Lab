# LEAD 实验与批次命名核对

核对时间：2026-12-06 15:30:45 CST。主机：tsl。目录：/root/TS-Lab-lead。

- 核对了全局索引、实验设计与结果文档、配置和脚本入口、项目日志及 AutoDL 数据盘产物。两个索引内容一致，只登记 `lead-v0-gradient-alignment` 和 `lead-method-search`。
- `lead-v0-gradient-alignment` 的统一批次为 `formal`，32 个任务的 1184 条去重结果均已完成，存在 `formal/.complete`。旧 smoke、rr、linear 和 expansion 记录归属该实验。
- `lead-method-search` 的 `pilot` 已完成 32 条。与实验同名的扩展批次剩余 352 条，索引中 176 条待门槛、176 条暂时停止。设计另列 `normalized-loss`，主入口默认启用，但全局索引无独立记录，数据盘未见产物目录。记录生成器仍使用 `pilot` 和 `lead-method-search` 两个批次名，共用索引区块。
- 命名残留包括空目录 `configs/lead/`、`logs/lead/` 和顶层旧名称日志，以及 `formal/development/` 和 `formal/provenance/` 中的历史证据。旧 `outputs/lead/` 不存在，脚本、附件与结果的现行兼容入口使用新名称。项目 README 只列出已完成的 `lead-v0-gradient-alignment`。
- 检查时未发现相关 Python 实验进程，默认 tmux server 未运行。检查使用目录枚举、索引字段和文本比对、Git 状态及进程列表；未启动任务或修改代码、索引和已有产物。
