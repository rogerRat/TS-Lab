# lead-method-search 全局改名

2026-12-06 14:07:18（北京时间）在 tsl 的 /root/TS-Lab-lead 完成实验和扩展批次改名。先导批次仍记为 pilot。同步更新运行入口、Python 模块、Conda 重建脚本和依赖锁、环境变量、配置、输出类别、文档索引、历史日志及结果文件名。

数据盘产物通过 outputs/lead-method-search 访问，运行日志通过 logs/lead-method-search 访问。已刷新脚本、附件和结果软链接，并同步改名源码归档中的旧引用。两个已退出的 tmux 终端记录归档到 logs/lead-method-search 下的 tmux-pipeline.log 和 tmux-gradient-audit.log。

扩展批次仍为中断，保留 32/384 个已完成组合和 138 个完成标记。核对 222 个数值数组、Parquet 文件及检查点的元数据。用现有结果重新生成 1,216 行汇总，逐行与已保存 CSV 比对一致，先导判定一致。已验证三个命令入口的帮助输出、重建脚本语法、索引生成和路径策略，13 项协议测试通过。
