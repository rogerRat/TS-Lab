#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
batch_dir=outputs/lead-method-search/tst-absplit-grad-align
mkdir -p "$batch_dir"
exec 8>"$batch_dir/.launch.lock"
flock -n 8
python -u scripts/exp/lead-method-search/record_tst_absplit_grad_align.py running
if python -u scripts/exp/lead-method-search/run_tst_absplit_grad_align.py "$@"; then
    python -u scripts/exp/lead-method-search/record_tst_absplit_grad_align.py finished
else
    status=$?
    python -u scripts/exp/lead-method-search/record_tst_absplit_grad_align.py failed
    exit "$status"
fi
