#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
group=lead-method-search/route-a
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$group/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$group/mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
queue_log="$PWD/logs/$group/launcher.log"
exec 2> >(tee -a "$PWD/logs/$group/stderr.log" >&2)
log_queue() {
    printf '%s-[route-a]-[queue]-[%s]\n' "$(date '+%F %T')" "$1" | tee -a "$queue_log"
}

exec 8>"outputs/$group/.launch.lock"
flock -n 8 || { log_queue "Another launcher owns this queue"; exit 1; }
exec 9<outputs/lead-method-search/tst-absplit-slct/.run.lock
flock -xn 9 || { log_queue "The reference batch still owns the GPU"; exit 1; }

worker_pid=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$worker_pid" ]] && kill -0 "$worker_pid" 2>/dev/null; then
        kill -TERM "$worker_pid" 2>/dev/null || true
        wait "$worker_pid" || true
    fi
    printf 'quit\n' | nvidia-cuda-mps-control 8>&- 9>&- || true
    log_queue "Exited status=$status arguments=$*"
    exit "$status"
}
nvidia-cuda-mps-control -d 8>&- 9>&-
trap 'finish "$@"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
log_queue "Starting $*"
python -u scripts/exp/lead-method-search/run_route_a.py "$@" 8>&- 9>&- &
worker_pid=$!
wait "$worker_pid"
