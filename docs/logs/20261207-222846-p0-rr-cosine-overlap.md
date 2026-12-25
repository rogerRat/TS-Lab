# 2026-12-07 1% RR 余弦与切片重叠复核

- 批次为 `lead-method-search/p0-rr-cosine-overlap`。北京时间 22:25:30 由 tmux 会话 `lead-p0-rr-cosine-overlap` 启动。22:28:22 完成 32/32 项任务，22:28:46 完成图表，无新增训练。
- 使用既有 Conda 环境，在项目根运行 `python -u scripts/exp/lead-method-search/run_p0_rr_cosine_overlap.py` 和 `python -u scripts/exp/lead-method-search/report_p0_rr_cosine_overlap.py`。原 P0、Route A 和实验 01 产物用于读取与字段核验。
- 首次汇总生成图后，NumPy 整型的配对任务计数导致 JSON 序列化失败。将计数改用 Python 整型，重跑汇总通过，复用了完整逐窗评分。
- 核验了 128 组池统计、32 份逐窗结果、直方图计数和绘图文件，并登记全局索引、启动时间批次表和研究树。 [批次设计](../exp/lead-method-search/p0-rr-cosine-overlap/exp.md) · [批次结果](../exp/lead-method-search/p0-rr-cosine-overlap/results.md)
