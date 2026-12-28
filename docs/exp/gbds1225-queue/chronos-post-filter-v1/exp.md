# gbds1225-queue/chronos-post-filter-v1

2026-12-28 创建并更新。启动 CST 2026-12-28 02:03:11。状态 已启动，等待 P0。

## 目的

P0 后统一依赖队列

## 方法与执行

next_queue_plan.py 写入四槽计划，tmux gbds-post-filter 内运行 followup_queue.py --batch。矩阵及分半重排独占调度槽。全部 P0 单元及自动对照汇总完成后释放依赖。P2 其余 RQ2.2、RQ3.2、RQ3.3 与 P3/P4 尚待相应开发和队列注册。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-queue/chronos-post-filter-v1`。
