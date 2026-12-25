# 项目与 Conda 环境统一命名

执行时间 2026-12-06 15:51:07（北京时间）。

- 项目环境统一放在 `/root/autodl-tmp/ts-lab-lead/envs/`。共验证 8 套 Conda 环境，`lead`、`lead-chronos2`、`lead-moirai2`、`lead-sundial`、`lead-timemoe`、`lead-timerxl`、`lead-timesfm`、`lead-time`。每套都验证了依赖和项目包的实际加载路径。
- 更新 Python 包、环境变量、安装器、容器、脚本和配置。项目数据、缓存及第三方源码使用本项目数据盘路径。原有共享目录及其他工作区保留。
- 使用新环境验证 TIME 和 FEV 各一项实际数据的窗口计数；Chronos-2 可访问 CUDA。校验梯度对齐的 1184 条结果，方法搜索未启动。
- 主测试套件 556 项通过、3 项跳过，实验协议 13 项通过。主测试套件以 outputs 下的临时目录运行，符合缓存路径约束。
- 含旧名称的 32 份历史日志原文归档至 `logs/history/20261206-155107-before-lead-naming.tar.gz`，逐份比对内容后移除明文副本。历史结果归档和其他工作区未修改。
