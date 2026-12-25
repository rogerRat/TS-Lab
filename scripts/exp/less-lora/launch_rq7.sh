#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export LESS_ADAM_SGD=1 LESS_SGD_SGD=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
name=less-lora-v0-sgd-sgd
mkdir -p "logs/$name/mps-rq7" "outputs/$name/mps-rq7"
trap 'tmux wait-for -S less-lora-rq7-finished || true' EXIT
exec 9>>outputs/less-lora-v0/.launch.lock
printf '%s-[rq7]-[queue]-[Waiting for the current GPU sequence]\n' "$(date '+%F %T')"
flock -x 9
test -f "outputs/$name/.complete"
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$name/mps-rq7"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$name/mps-rq7"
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
    tmux wait-for -S less-lora-rq7-finished 9>&- || true
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python -u scripts/exp/less-lora/rq7.py 9>&- &
worker=$!
wait "$worker"
