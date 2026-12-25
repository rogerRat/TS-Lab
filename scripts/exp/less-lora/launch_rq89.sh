#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export LESS_SGD_SGD=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
workers=${RQ89_WORKERS:-4}
exec 9>>outputs/less-lora-v0/.launch.lock
flock -n -x 9
start=$SECONDS
worker=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
        kill -TERM "$worker"
        wait "$worker" || true
    fi
    printf "%s-[rq89]-[exit]-[status=%d wall_seconds=%d outputs=outputs/less-lora-v0-sgd-sgd/followups/rq9-loss-probe,outputs/less-lora-v0-sgd-longwarm]\n" "$(date "+%F %T")" "$status" "$((SECONDS-start))"
    exit "$status"
}
trap finish EXIT
trap "exit 130" INT
trap "exit 143" TERM
run() {
    local script="$1"
    if [[ $(df --output=avail -B1 outputs | tail -1) -lt $((12*1024**3)) ]]; then
        printf "%s-[rq89]-[storage]-[Free disk below the 12 GiB reserve]\n" "$(date "+%F %T")"
        return 1
    fi
    python -u "scripts/exp/less-lora/$script.py" --workers "$workers" 9>&- &
    worker=$!
    wait "$worker"
    worker=
}
unset LESS_RR_RESIDENT_GIB
run rq9
export LESS_RR_RESIDENT_GIB=24 LESS_RR_MEMMAP_GIB=24 LESS_RR_ROW_BLOCK=2048
run rq8_matrix
