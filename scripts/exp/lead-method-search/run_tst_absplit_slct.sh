#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/lead-method-search/tst-absplit-slct/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/lead-method-search/tst-absplit-slct/mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
queue_log="$(dirname "$CUDA_MPS_LOG_DIRECTORY")/queue.log"
log_queue() {
    printf '%s-[tst-absplit-slct]-[queue]-[%s]\n' "$(date '+%F %T')" "$1" | tee -a "$queue_log"
}

# A duplicate invocation must exit before it can start or stop this batch's MPS daemon.
exec 8>"$(dirname "$CUDA_MPS_PIPE_DIRECTORY")/.launch.lock"
if ! flock -n 8; then
    log_queue "Another launcher already owns this batch"
    exit 1
fi

# Keep the predecessor lock through GPU work so a restart cannot overlap this job.
exec 9<outputs/lead-method-search/tst-slct-abs/.run.lock
log_queue "Waiting for the preceding batch to release its run lock"
flock -x 9
log_queue "GPU handoff acquired"
nvidia-cuda-mps-control -d 8>&- 9>&-
trap 'printf "quit\n" | nvidia-cuda-mps-control 8>&- 9>&-' EXIT
if python -u scripts/exp/lead-method-search/run_tst_absplit_slct.py "$@" 8>&- 9>&-; then
    python -u scripts/exp/lead-method-search/record_tst_absplit_slct.py 8>&- 9>&-
else
    status=$?
    python -u scripts/exp/lead-method-search/record_tst_absplit_slct.py 8>&- 9>&-
    exit "$status"
fi
