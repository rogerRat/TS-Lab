#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
group=lead-method-search/p0-temporal-nms-rr
mkdir -p "outputs/$group" "logs/$group"
log_queue() {
    printf '%s-[p0-temporal-nms-rr]-[queue]-[%s]\n' "$(date '+%F %T')" "$1" | tee -a "logs/$group/launcher.log"
}
exec 8>>"outputs/$group/.launch.lock"
if [[ "${1:-}" == train ]]; then
    log_queue "Training queue accepted; waiting for the selection lock"
    flock -x 8
else
    flock -xn 8
fi
exec 9<outputs/lead-method-search/route-a/.launch.lock
flock -xn 9
exec 7<outputs/lead-method-search/p0-union-controls/.launch.lock
flock -xn 7
exec 6<outputs/lead-method-search/tst-absplit-slct/.run.lock
flock -xn 6
case "${1:-}" in
    select)
        exec python -u scripts/exp/lead-method-search/select_p0_temporal_nms_rr.py
        ;;
    train)
        if [[ -f "outputs/$group/.complete" ]]; then
            log_queue "Batch is already complete"
            exit 0
        fi
        if [[ ! -f "outputs/$group/selections/.complete" ]]; then
            log_queue "Resuming incomplete selection before training"
            python -u scripts/exp/lead-method-search/select_p0_temporal_nms_rr.py || {
                log_queue "Selection failed; training did not start"
                exit 1
            }
        fi
        log_queue "Selections complete; launching 96 paired training cells"
        export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$group/mps"
        export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$group/mps"
        mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
        nvidia-cuda-mps-control -d 6>&- 7>&- 8>&- 9>&-
        worker_pid=
        cleanup() {
            local status=$?
            trap - EXIT
            if [[ -n "$worker_pid" ]] && kill -0 "$worker_pid" 2>/dev/null; then
                kill -TERM "$worker_pid"
                wait "$worker_pid" || true
            fi
            printf 'quit\n' | nvidia-cuda-mps-control 6>&- 7>&- 8>&- 9>&- || true
            log_queue "Training exited status=$status"
            exit "$status"
        }
        trap cleanup EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        trap 'exit 129' HUP
        python -u scripts/exp/lead-method-search/train_p0_temporal_nms_rr.py 6>&- 7>&- 8>&- 9>&- &
        worker_pid=$!
        wait "$worker_pid"
        ;;
    *)
        printf '%s\n' 'Usage: run_p0_temporal_nms_rr.sh {select|train}' >&2
        exit 2
        ;;
esac
