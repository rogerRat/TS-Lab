# tst-absplit-slct 正式批次提交

通过 32 项实际任务的参考缓存、目标区间与折覆盖预检，均满足两折选数条件。使用五窗口样例验证仅向对侧模型发送上下文、将预测拼回原序、使用全量原口径聚合。报告样例验证五种方法排名和逐任务胜场表。

在远程 tmux 会话 `lead-tst-absplit-slct` 提交 `bash scripts/exp/lead-method-search/run_tst_absplit_slct.sh --workers 12 --rank-workers 8`。等待 `tst-slct-abs` 的运行锁释放，再独占 GPU 执行选数和 192 次微调。完成后自动发布 96 项配对评测及结果比较。
