# 启动顺序与批次索引

> 旧正式批次 `bf16-dense-v1` 已废弃。依赖双侧 Adam 选集的结果仅供方法错误复盘。正式替代批次为 [less-lora-v0/adam-sgd](../less-lora-v0/adam-sgd/exp.md)。

| 实际启动时间 | 批次完整代号 | 状态 |
| --- | --- | --- |
| 2026-12-08T02:20:35+08:00 | [`less-lora/formal-pilot`](formal-pilot/exp.md) | 已完成 |
| 2026-12-08T02:44:16+08:00 | [`less-lora/s00-lora-calib`](s00-lora-calib/exp.md) | 已完成 |
| 2026-12-08T02:50:40+08:00 | [`less-lora/s00-warmup-selfcos`](s00-warmup-selfcos/exp.md) | 已完成 |
| 2026-12-08T08:11:17+08:00 | [`less-lora/s01-grad-cache`](s01-grad-cache/exp.md) | 已完成 |
| 2026-12-08T11:56:08+08:00 | [`less-lora/formal-scale-pilot`](formal-scale-pilot/exp.md) | 已完成 |
| 2026-12-08T12:10:12+08:00 | [`less-lora/s1-base-tstt-seed-1`](s1-base-tstt-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:10:26+08:00 | [`less-lora/s1-base-tstt-seed-2`](s1-base-tstt-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:10:36+08:00 | [`less-lora/s1-base-slct-rand-seed-1`](s1-base-slct-rand-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:10:36+08:00 | [`less-lora/s1-base-slct-rand-seed-2`](s1-base-slct-rand-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:16:55+08:00 | [`less-lora/s1-base-union-rand-seed-1`](s1-base-union-rand-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:17:40+08:00 | [`less-lora/s1-base-union-rand-seed-2`](s1-base-union-rand-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:17:47+08:00 | [`less-lora/s1-base-zeroshot-seed-1`](s1-base-zeroshot-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:17:48+08:00 | [`less-lora/s1-base-zeroshot-seed-2`](s1-base-zeroshot-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:17:52+08:00 | [`less-lora/s1-base-reft-seed-1`](s1-base-reft-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T12:17:53+08:00 | [`less-lora/s1-base-reft-seed-2`](s1-base-reft-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T13:15:36+08:00 | [`less-lora/s1-slct-hist-rr-cos-seed-1`](s1-slct-hist-rr-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:15:36+08:00 | [`less-lora/s1-slct-hist-rr-cos-seed-2`](s1-slct-hist-rr-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:15:36+08:00 | [`less-lora/s1-slct-hist-rr-dot-seed-1`](s1-slct-hist-rr-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:15:36+08:00 | [`less-lora/s1-slct-hist-rr-dot-seed-2`](s1-slct-hist-rr-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:23:11+08:00 | [`less-lora/s1-slct-hist-linear-cos-seed-1`](s1-slct-hist-linear-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:23:33+08:00 | [`less-lora/s1-slct-hist-linear-cos-seed-2`](s1-slct-hist-linear-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:23:42+08:00 | [`less-lora/s1-slct-hist-linear-dot-seed-1`](s1-slct-hist-linear-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:23:47+08:00 | [`less-lora/s1-slct-hist-linear-dot-seed-2`](s1-slct-hist-linear-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:28:57+08:00 | [`less-lora/s1-slct-tst-rr-cos-seed-1`](s1-slct-tst-rr-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:29:39+08:00 | [`less-lora/s1-slct-tst-rr-cos-seed-2`](s1-slct-tst-rr-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:29:46+08:00 | [`less-lora/s1-slct-tst-rr-dot-seed-1`](s1-slct-tst-rr-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:29:55+08:00 | [`less-lora/s1-slct-tst-rr-dot-seed-2`](s1-slct-tst-rr-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:39:35+08:00 | [`less-lora/s1-slct-tst-linear-cos-seed-1`](s1-slct-tst-linear-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:39:36+08:00 | [`less-lora/s1-slct-tst-linear-cos-seed-2`](s1-slct-tst-linear-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:39:39+08:00 | [`less-lora/s1-slct-tst-linear-dot-seed-1`](s1-slct-tst-linear-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T13:39:43+08:00 | [`less-lora/s1-slct-tst-linear-dot-seed-2`](s1-slct-tst-linear-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T17:51:43+08:00 | [`less-lora/s01-grad-audit`](s01-grad-audit/exp.md) | 已完成 |
| 2026-12-08T18:33:26+08:00 | [`less-lora/s2-ab-abs-seed-0`](s2-ab-abs-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:34:12+08:00 | [`less-lora/s2-hist-recent-n-seed-0`](s2-hist-recent-n-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:34:34+08:00 | [`less-lora/s2-hist-early-n-seed-0`](s2-hist-early-n-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:34:44+08:00 | [`less-lora/s1-slct-tst-linear-dot-seed-0`](s1-slct-tst-linear-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:36:55+08:00 | [`less-lora/s1-union-hist-rr-cos-seed-0`](s1-union-hist-rr-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:37:35+08:00 | [`less-lora/s1-union-hist-rr-dot-seed-0`](s1-union-hist-rr-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:37:40+08:00 | [`less-lora/s1-union-hist-linear-cos-seed-0`](s1-union-hist-linear-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:37:41+08:00 | [`less-lora/s1-union-hist-linear-dot-seed-0`](s1-union-hist-linear-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:38:00+08:00 | [`less-lora/s1-union-tst-rr-cos-seed-0`](s1-union-tst-rr-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:38:16+08:00 | [`less-lora/s1-union-tst-rr-dot-seed-0`](s1-union-tst-rr-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:38:26+08:00 | [`less-lora/s1-union-tst-linear-cos-seed-0`](s1-union-tst-linear-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:39:30+08:00 | [`less-lora/s1-union-tst-linear-dot-seed-0`](s1-union-tst-linear-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:40:02+08:00 | [`less-lora/s1-slct-hist-rr-cos-ckpt100-seed-0`](s1-slct-hist-rr-cos-ckpt100-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:40:12+08:00 | [`less-lora/s1-union-hist-rr-cos-ckpt100-seed-0`](s1-union-hist-rr-cos-ckpt100-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:42:29+08:00 | [`less-lora/s1-base-zeroshot-seed-0`](s1-base-zeroshot-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:42:29+08:00 | [`less-lora/s1-base-reft-seed-0`](s1-base-reft-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:42:53+08:00 | [`less-lora/s1-base-tstt-seed-0`](s1-base-tstt-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:43:05+08:00 | [`less-lora/s1-base-full-seed-0`](s1-base-full-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:43:05+08:00 | [`less-lora/s1-base-slct-rand-seed-0`](s1-base-slct-rand-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:43:11+08:00 | [`less-lora/s1-base-union-rand-seed-0`](s1-base-union-rand-seed-0/exp.md) | 旧队列已停止，完成单元可复用 |
| 2026-12-08T18:43:12+08:00 | [`less-lora/s1-slct-hist-rr-cos-seed-0`](s1-slct-hist-rr-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:43:26+08:00 | [`less-lora/s1-slct-hist-rr-dot-seed-0`](s1-slct-hist-rr-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:43:56+08:00 | [`less-lora/s1-slct-hist-linear-cos-seed-0`](s1-slct-hist-linear-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:44:01+08:00 | [`less-lora/s1-slct-hist-linear-dot-seed-0`](s1-slct-hist-linear-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:44:03+08:00 | [`less-lora/s1-slct-tst-rr-cos-seed-0`](s1-slct-tst-rr-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:44:42+08:00 | [`less-lora/s1-slct-tst-rr-dot-seed-0`](s1-slct-tst-rr-dot-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:45:29+08:00 | [`less-lora/s1-slct-tst-linear-cos-seed-0`](s1-slct-tst-linear-cos-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 2026-12-08T18:45:40+08:00 | [`less-lora/s2-ab-signed-seed-0`](s2-ab-signed-seed-0/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-base-full-seed-1`](s1-base-full-seed-1/exp.md) | 旧队列已停止，完成单元可复用 |
| 待运行记录 | [`less-lora/s1-base-full-seed-2`](s1-base-full-seed-2/exp.md) | 旧队列已停止，完成单元可复用 |
| 待运行记录 | [`less-lora/s1-union-hist-rr-cos-seed-1`](s1-union-hist-rr-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-rr-cos-seed-2`](s1-union-hist-rr-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-rr-dot-seed-1`](s1-union-hist-rr-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-rr-dot-seed-2`](s1-union-hist-rr-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-linear-cos-seed-1`](s1-union-hist-linear-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-linear-cos-seed-2`](s1-union-hist-linear-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-linear-dot-seed-1`](s1-union-hist-linear-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-linear-dot-seed-2`](s1-union-hist-linear-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-rr-cos-seed-1`](s1-union-tst-rr-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-rr-cos-seed-2`](s1-union-tst-rr-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-rr-dot-seed-1`](s1-union-tst-rr-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-rr-dot-seed-2`](s1-union-tst-rr-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-linear-cos-seed-1`](s1-union-tst-linear-cos-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-linear-cos-seed-2`](s1-union-tst-linear-cos-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-linear-dot-seed-1`](s1-union-tst-linear-dot-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-tst-linear-dot-seed-2`](s1-union-tst-linear-dot-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-slct-hist-rr-cos-ckpt100-seed-1`](s1-slct-hist-rr-cos-ckpt100-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-slct-hist-rr-cos-ckpt100-seed-2`](s1-slct-hist-rr-cos-ckpt100-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-rr-cos-ckpt100-seed-1`](s1-union-hist-rr-cos-ckpt100-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s1-union-hist-rr-cos-ckpt100-seed-2`](s1-union-hist-rr-cos-ckpt100-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-ab-signed-seed-1`](s2-ab-signed-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-ab-signed-seed-2`](s2-ab-signed-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-ab-abs-seed-1`](s2-ab-abs-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-ab-abs-seed-2`](s2-ab-abs-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-hist-recent-n-seed-1`](s2-hist-recent-n-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-hist-recent-n-seed-2`](s2-hist-recent-n-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-hist-early-n-seed-1`](s2-hist-early-n-seed-1/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
| 待运行记录 | [`less-lora/s2-hist-early-n-seed-2`](s2-hist-early-n-seed-2/exp.md) | 已废弃（双侧 Adam 参考梯度错误） |
