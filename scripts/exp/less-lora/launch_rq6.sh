#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LESS_ADAM_SGD=1
mode="$1"
shift
name=less-lora-v0-sgd-sgd
mkdir -p "logs/$name/mps" "outputs/$name/mps"
exec 9>>outputs/less-lora-v0/.launch.lock
flock -x 9
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$name/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$name/mps"
nvidia-cuda-mps-control -d 9>&-
worker=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
        kill -TERM "$worker"
        wait "$worker" || true
    fi
    printf 'quit\n' | nvidia-cuda-mps-control 9>&- || true
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if [[ "$mode" == b128 ]]; then
    unset LESS_SGD_SGD
    python -u scripts/exp/less-lora/block_b128.py "$@" 9>&- &
else
    export LESS_SGD_SGD=1
    attempts=1
    if [[ "$mode" == formal ]]; then
        attempts=2
    fi
    for ((attempt=1; attempt<=attempts; attempt++)); do
        python -u scripts/exp/less-lora/sgd_sgd.py "$mode" "$@" 9>&- &
        worker=$!
        if wait "$worker"; then
            exit 0
        else
            status=$?
        fi
        worker=
        if ((attempt < attempts)) && ((status != 130 && status != 143)); then
            printf '%s-[less-lora]-[retry]-[Exit %d; resuming saved progress]\n' "$(date '+%F %T')" "$status"
        else
            exit "$status"
        fi
    done
fi
worker=$!
wait "$worker"
