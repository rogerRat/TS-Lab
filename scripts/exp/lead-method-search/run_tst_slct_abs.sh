#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/lead-method-search/tst-slct-abs/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/lead-method-search/tst-slct-abs/mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
trap 'printf "quit\n" | nvidia-cuda-mps-control' EXIT
python -u scripts/exp/lead-method-search/run_tst_slct_abs.py "$@"
