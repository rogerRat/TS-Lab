# lead-method-search 全量批次代理窗口中断排查

2026-12-06 12:18（北京时间），核查 `lead-method-search`。12:08:45，准备进程在 `time/SG_PM25/H/pxyfut` 抛出 `ValueError: No finite safe proxy-tail context`，子进程返回 1，主进程记录批次中断。证据见 归档终端记录 `logs/lead-method-search/tmux-pipeline.log`，以及 `logs/lead-method-search/prepare_20261206112230.log` 和 `logs/lead-method-search/pipeline_20261206112213.log`。文件日志的通用执行摘要只显示 `completed_or_terminated`，具体异常见归档终端记录。

在现有 Conda 环境 `/root/autodl-tmp/ts-lab-lead/envs/lead` 下通过 `protocol_task` 读取冻结数据，并直接调用 `pxyfut_build_ref.tails` 复现异常。5 个通道各检查末尾 4 个 1024 点上下文，每个窗口均有 15 个非有限值。按原步长 64 在历史安全切点以内继续向前查找，各通道最近的 4 个全有限窗口结束位置均为 33680、33616、33552、33488，最近窗口距离安全切点 34320 有 640 点。测试起点为 36480。

结果索引记录已完成 32/384。该任务的历史缓存和检索选集已有 `.complete`，代理选集尚无完成标记。当前为原全量批次，同目录中的旧产物保留。

待确认修订：每通道沿原步长从安全切点回溯，取最近至多 4 个全有限的 1024 点窗口，记录实际回溯距离和窗口数。若整个任务仍无合格窗口，记录任务级错误。续跑前应核查已完成任务的窗口选择是否受规则变化影响。建议同时将任务、阶段和原始异常写入文件日志。此次只完成诊断和数据级验证，未改选窗代码或重启实验。
