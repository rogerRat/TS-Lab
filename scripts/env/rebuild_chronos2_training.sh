#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
environment_root="${GBDS_INSTALL_ROOT:-/root/autodl-tmp/ts-lab-gbds}/envs"
prefix="$(realpath -m -- "${1:-$environment_root/gbds-chronos2}")"
[[ "${prefix##*/}" == gbds-chronos2 ]] || {
    echo "The Chronos-2 training prefix must be named gbds-chronos2." >&2
    exit 2
}
[[ ! -e "$prefix" ]] || { echo "Target already exists: $prefix" >&2; exit 1; }

conda_executable="${CONDA_EXE:-$(command -v conda || true)}"
conda_executable="${conda_executable:-/root/miniconda3/bin/conda}"
source "$("$conda_executable" info --base)/etc/profile.d/conda.sh"
locks="$project/requ/project/chronos2-training"
conda create --yes --prefix "$prefix" --file "$locks/conda-linux-64.lock"
conda activate "$prefix"
python -m pip install --no-deps --no-build-isolation \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r <(sed '/^fev @ /d' "$locks/pip.lock")
python -m pip install --no-deps --no-build-isolation "$(grep '^fev @ ' "$locks/pip.lock")"
python -m pip check
python -c 'import chronos, fev, numpy, pyarrow, torch; assert torch.__version__ == "2.7.1+cu128"'
