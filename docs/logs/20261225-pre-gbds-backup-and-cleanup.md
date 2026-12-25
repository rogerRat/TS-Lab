# 2026-12-25 pre-gbds 实验结果归档至 ModelScope 与非结果大文件清理日志

## 基本信息
- **操作时间**：2026-12-25 14:45–14:55 (CST)
- **涉及批次**：`pre-gbds` 全部历史批次（`lead-v0-gradient-alignment`、`lead-method-search`、`less-lora`、`less-lora-v0`、`less-lora-v0-sgd-sgd`、`less-lora-v0-sgd-longwarm`、`less-lora-v0-dynamic`）
- **归档仓库**：ModelScope 国际站私有数据集 `https://www.modelscope.ai/datasets/longRat/pre-gbds`
- **对应日志**：`logs/ms-upload-pre-gbds-20261225.log`、`logs/pre-gbds-cleanup-20261225.log`

## 1. 完整结果上传与校验
- 共打包上传 **12 个文件**（含根目录零背景说明 `README.md`、`MANIFEST.json` 及 10 个 `.tar.gz` 压缩归档），覆盖 **98,412 个原始文件**（未压缩 **1.84 GiB**，压缩后 **370.57 MiB**）：
  - `docs.tar.gz`（454 文件，369 KiB）
  - `logs.tar.gz`（1,154 文件，6.81 MiB）
  - `git_meta.tar.gz`（5 文件，66 KiB，记录 `HEAD=55bb3b4` 及未提交 diff）
  - `results_lead.tar.gz`（14,607 文件，7.60 MiB）
  - `results_less_lora.tar.gz`（7,482 文件，17.45 MiB）
  - `results_less_lora_v0.tar.gz`（25,591 文件，23.36 MiB）
  - `results_less_lora_v0_sgd_sgd.tar.gz`（22,319 文件，100.95 MiB）
  - `results_less_lora_v0_sgd_longwarm.tar.gz`（11,380 文件，6.28 MiB）
  - `results_less_lora_v0_dynamic.tar.gz`（13,037 文件，1.31 MiB，含 `rq10-sgd` 768/768 与 `rq10-adamw` 当前快照）
  - `selections_manifests.tar.gz`（2,383 文件，206.37 MiB，完整保留所有选集窗口索引清单）
- 校验结果：远端 12/12 文件存在且字节大小与本地 100% 一致。
- 备注：此前曾临时建过 `longRat/tslab-gbds-results-20261225`，因 ModelScope API token 不支持 API 删除仓库，需在网页端 `https://www.modelscope.ai` 手动删除该空/半成品临时仓库。

## 2. 非结果大文件安全清理
- 共安全删除 **10,547 个**可重建的非结果二进制缓存/检查点文件及临时测试目录，累计释放 **299.12 GiB**（其中 `score-matrices` 135.80 GiB、4 份 `s01-grad-cache` 合计 141.30 GiB、各类 `.safetensors`/`.pt`/中间 `.npz` 约 21.65 GiB、临时 staging 370.57 MiB）。
- **严格保留项**：
  - 全部 `.json / .jsonl / .csv / .tsv / .md / .png / .yaml / .parquet / .complete` 结果文件与全部 `docs/`、`logs/`；
  - 全部 `selections/*.npz` 与随机基线窗口索引清单（~641 MiB）；
  - `less-lora/s00-warmup-selfcos/ckpt-{0,100,500,1000}.pt`（~239 MiB，备 `RQ2.0b` 旧 AdamW 4 因素审计使用）；
  - 正在 `tmux rq10` 中运行的 `outputs/less-lora-v0-dynamic/rq10-adamw/` 完整未动；
  - `envs/.retired/pre-gbds`（67 GiB）暂未删除，待用户确认是否一并清理。
