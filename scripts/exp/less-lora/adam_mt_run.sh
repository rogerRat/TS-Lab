#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$PWD/outputs/less-lora/s01-grad-audit/adam-mt-ablation"
mkdir -p "$root" logs/less-lora/adam-mt-mps
exec 8>>"$root/.audit.lock"
flock -xn 8
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/less-lora/mps"
python -u scripts/exp/less-lora/adam_mt_audit.py --preview --workers 2
python -u scripts/exp/less-lora/adam_mt_audit.py --workers 2
python -u scripts/exp/less-lora/adam_mt_select.py adam

# Wait on the original lock without writing its file.
exec 9<"$PWD/outputs/less-lora/.launch.lock"
flock -x 9
export CUDA_MPS_PIPE_DIRECTORY="$root/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/less-lora/adam-mt-mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"
nvidia-cuda-mps-control -d 8>&- 9>&-
worker=
cleanup() {
    local code=$?
    trap - EXIT
    if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
        kill -TERM "$worker"
        wait "$worker" || true
    fi
    printf 'quit\n' | nvidia-cuda-mps-control 8>&- 9>&- || true
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
python -u scripts/exp/less-lora/adam_mt_select.py raw --workers 4 8>&- 9>&- &
worker=$!
wait "$worker"

