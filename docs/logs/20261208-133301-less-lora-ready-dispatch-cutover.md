# LESS-LoRA 持续调度切换验收

任务 11 的历史 Cos 矩阵完成并通过文件事件触发交接。旧训练子进程继承了忽略 SIGINT 的处理，已在核对父子 PID 后以 SIGTERM 退出；没有完成标记的在途训练由新队列重新领取。新进程显式恢复 SIGINT/SIGTERM 的中断处理。

13:32:51 新队列 less-lora-ready-feed 已启用 continuous-ready-v2，启动 6 个重叠训练进程并确认已开始派发。既有矩阵、选集和已完成单元复用，仍按 Stage 1 全量训练完成后做 Stage 2；种子优先顺序尚未切换。
