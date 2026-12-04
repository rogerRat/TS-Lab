# LEAD linear 实现与冒烟

2026-12-04 服务器时间 16:31。新增 linear 选择入口与回归测试，按平均余弦全局选取预算内的唯一源窗口。启动 `run.py --mode smoke --selector linear`，复用原热身和源梯度块。Finland 六臂冒烟完成，训练每臂 64 slots，rolling 评测每臂 46 个窗口。

日志为 `logs/smoke-linear-console.log`。正式批次待确认。
