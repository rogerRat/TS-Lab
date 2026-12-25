#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
group=lead-method-search/p0-fullgrad-pressure
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$group/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$group/mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
exec 8>>"outputs/$group/.launch.lock"
flock -xn 8
exec 9<outputs/lead-method-search/route-a/.launch.lock
flock -xn 9
exec 7<outputs/lead-method-search/p0-union-controls/.launch.lock
flock -xn 7
exec 6<outputs/lead-method-search/p0-temporal-nms-rr/.launch.lock
flock -xn 6
log_queue() {
    printf '%s-[p0-fullgrad-pressure]-[queue]-[%s]\n' "$(date '+%F %T')" "$1" | tee -a "logs/$group/launcher.log"
}
worker_pid=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$worker_pid" ]] && kill -0 "$worker_pid" 2>/dev/null; then
        kill -TERM "$worker_pid"
        wait "$worker_pid" || true
    fi
    printf 'quit\n' | nvidia-cuda-mps-control 6>&- 7>&- 8>&- 9>&- || true
    log_queue "Exited status=$status"
    exit "$status"
}
nvidia-cuda-mps-control -d 6>&- 7>&- 8>&- 9>&-
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
log_queue "Queue accepted"
python -u scripts/exp/lead-method-search/run_p0_fullgrad_pressure.py "$@" 6>&- 7>&- 8>&- 9>&- &
worker_pid=$!
wait "$worker_pid"
