# 运维与排障记录：RQ8 大参考集 RR 静态矩阵超出容器 62 GiB 内存上限导致页抖动卡死

- **记录时间**：2026-12-12 00:22 CST
- **涉及批次**：`less-lora-v0-sgd-longwarm`（RQ8，`tmux` 会话 `rq89`）
- **定位分类**：远程服务器运行环境与资源编排问题（不涉及实验结论，仅归档于运维日志）

## 1. 故障现象

- `2026-12-11 21:34:04` 起，`rq8_matrix.py --workers 4` 在执行 `select/05/hist-rr-cos` 时连续卡滞 2.6 小时无进展。
- GPU 利用率跌至 0%（显存常驻 26,660 MiB），CPU 占用接近满载，容器内新起 Python 进程与 SSH 均出现假死，最终重启容器恢复。
- 重启前抓取消耗指标：
  - 容器 cgroup 内存上限（`/sys/fs/cgroup/memory.max`）：**62.00 GiB**（66,571,993,088 bytes），**注意 `free -m` 显示的 503 GiB 为宿主机物理内存，不可作为容器可用内存判断依据**；
  - 容器 cgroup CPU 配额（`/sys/fs/cgroup/cpu.max`）：**12 核**（`1200000 100000`）；
  - 故障时 `memory.current` 顶满至 **60.13 / 62.00 GiB**，主进程 RSS 达 **58.19 GiB**，累计 `read_bytes` 飙升至 **3.756 TB**（每 15 分钟暴涨 ~260 GB），持续以 ~3.3 GB/s 发生剧烈 Page Cache Thrashing。

## 2. 根因分析

1. **超大参考集直接分配纯内存 `float32` 矩阵超限**：
   - `scripts/exp/less-lora/selection.py` 原 `score_matrix()` 直接执行 `np.empty((width, len(self.source)), dtype=np.float32)`。
   - 在 `len(source) = 1,430,533` 下，以下任务的 `hist` 静态 `float32` 矩阵直接超过或逼近容器 62 GiB 内存上限：
     - Task 09（49,708 窗，截断 `width=14,305`）：**76.23 GiB**
     - Task 10（16,152 窗，截断 `width=14,305`）：**76.23 GiB**
     - Task 05（13,422 窗，`width=13,422`）：**71.53 GiB**（本次触发卡死）
     - Task 26（9,474 窗）：**50.49 GiB**
   - 匿名内存顶满 62 GiB 后，内核疯狂逐出并重读共享库与数据文件页，拖死整个容器的 CPU 与 I/O。
2. **选数阶段 `Ranker` 未跨任务复用**：
   - 原 `selection()` 每次调用均重新构造 `Ranker`，导致 `LESS_RR_RESIDENT_GIB=24` 常驻候选库每任务每方法都重建销毁（全量 32×9=288 次），且原按任务内交替执行 `cos`/`dot`/`ckpt-terminal`，加剧磁盘 I/O。

## 3. 修复措施

1. **修改 `scripts/exp/less-lora/selection.py`**（原文件已备份为 `selection.py.pre_memmap_bak`）：
   - 严格保持“先完整产出静态 FP32 评分矩阵 → 再纯 CPU replay”协议，数值结果完全等价。
   - 当静态矩阵字节数超过安全阈值（默认 `LESS_RR_MEMMAP_GIB=24` GiB）时，自动在 `root/.rr-tmp/` 下创建临时 `float32` `np.memmap`（检查剩余磁盘须满足矩阵大小 + 12 GiB 安全预留）；
   - 改为按行块（默认 `LESS_RR_ROW_BLOCK=2048` 行，RAM 缓冲约 10.9 GiB）顺序写入 `memmap` 并 `flush`，写完即用 `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` 提示内核回收页缓存；
   - `cpu_replay_rr` 顺序扫描 `memmap` 时每 256 行回收已读页；`finally` 中强制关闭并 `unlink` 临时文件，不残留磁盘占用。
   - 新增模块级 `get_ranker()` / `clear_ranker_cache()`，在同一 `(checkpoints, metric)` 下跨任务复用 24 GiB GPU 候选库。
2. **修改 `scripts/exp/less-lora/rq8_matrix.py`**（原文件已备份为 `rq8_matrix.py.pre_memmap_bak`）：
   - 选数阶段改为按 `(cos, [4000,6000])` → `(dot, [4000,6000])` → `(cos, [6000])` 三组顺序遍历 32 项任务，将 24 GiB 候选库加载次数从 288 次降至 3 次；
   - 选数完成后显式调用 `clear_ranker_cache()` 释放 GPU 显存并清理 `.rr-tmp`，再进入 4-worker `train_cells()`。

## 4. 修复后复测与监控结果

- `00:14:36` 在 `tmux` 会话 `rq89` 中重拉 `LESS_RR_RESIDENT_GIB=24 LESS_RR_MEMMAP_GIB=24 LESS_RR_ROW_BLOCK=2048 bash scripts/exp/less-lora/launch_rq89.sh`。
- **Task 05（`select/05/hist-rr-cos`，`13422x1430533`，71.53 GiB）实测通过**：
  - 静态矩阵构建：`249.66s`（`mode=memmap, row_block=2048`），匿名内存 `anon` 稳定在 `12.61 GiB`（写完后降至 `1.71 GiB`）；
  - 纯 CPU replay 完成后自动删除 72 GiB 临时文件，`/root/autodl-tmp` 剩余空间恢复至 `118 GiB`（79%）；
  - 总耗时约 6 分钟即完成此前卡死 2.6 小时的任务。
- **后续推进验证（截至 `00:22:07`）**：
  - 已顺利跑完 Task 05 全部 `cos`、Task 06 全部 `cos`，进入 Task 07；
  - 得益于 `Ranker` 复用，`linear-cos` 单任务耗时从 13–22s 降至 **6.7s**；
  - 容器内存稳在 `21.54 GiB`（`anon=1.31 GiB`，`file_dirty=0.00 GiB`），运行平稳。

## 5. 后续防踩坑规范（远程容器）

- 在 AutoDL 容器内评估内存预算时，**必须以 `/sys/fs/cgroup/memory.max`（当前 62 GiB）和 `/sys/fs/cgroup/cpu.max`（当前 12 核）为准**，严禁以 `free -m` / `nproc` 的宿主机数值做内存或并发规划。
- 任何超过 24 GiB 的稠密矩阵均不得直接 `np.empty` 常驻匿名内存，必须使用分块流式 `memmap` + `posix_fadvise(DONTNEED)` 并在 `finally` 中回收临时文件。
