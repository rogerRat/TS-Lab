# LEAD v0 初始化与冒烟

2026-12-04（服务器 Asia/Shanghai）。从 dev 创建 lead，因为 TIME 的两种固定窗口几何不同，将源和参考分别按 128 和 64 取窗。按用户确认将 hist 和 oracle 切换为逐参考窗口轮询、全局不放回。更新协议、配置、实验入口、测试和进度索引。

Finland GPU 冒烟于 16:14:52 启动、16:15:31 完成。日志见 `logs/smoke-console.log`，环境创建日志见 `logs/env.log`。另实测 1024 窗口的投影梯度吞吐。正式批次均待确认。
