# 第三方库处理规范

本项目采用**集中锁版本、分类只读接入、内部适配**原则，不用 Git Submodule，不改第三方源码：

1. **标准 Python 包**（`chronos`、`fev`、`TIME`、`logix`、`uni2ts`、`timesfm`）：在 `requ/` 与 `*.lock` 锁版本/Commit，经 `_install.sh` 缓存后以**非 editable**（`pip install --no-deps`）装入各 Conda 环境；运行时仅 `import`，不依赖 `third_parties/`。
2. **裸源码仓（方案 A）**（`Time-MoE-pinned`、`LP_Mirror`）：按 `.lock` 只读检出至独立 `third_parties/`，由 `configs/paths.py` 校验 Commit，仅在单一适配层挂载。
3. **无开源/跨模态基线**：收口于 `baselines/`，并在 `contract.py` 与 `baselines.lock` 登记锚点。

仅本项目本体用 `-e` 安装，所有第三方均只读隔离，防多环境污染。
