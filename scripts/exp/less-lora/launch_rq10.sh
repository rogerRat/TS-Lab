#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/ts-lab-gbds/envs/gbds-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=src:scripts/exp/less-lora:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

workers=${RQ10_WORKERS:-3}
mkdir -p outputs/less-lora-v0-dynamic logs
exec 9>>outputs/less-lora-v0-dynamic/.launch.lock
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
    printf "%s-[rq10]-[exit]-[status=%d wall_seconds=%d outputs=outputs/less-lora-v0-dynamic]\n" \
        "$(date "+%F %T")" "$status" "$((SECONDS-start))"
    exit "$status"
}
trap finish EXIT
trap "exit 130" INT
trap "exit 143" TERM

check_disk() {
    if [[ $(df --output=avail -B1 outputs | tail -1) -lt $((12*1024**3)) ]]; then
        printf "%s-[rq10]-[storage]-[Free disk below 12 GiB reserve]\n" "$(date "+%F %T")"
        return 1
    fi
}

run_opt() {
    local opt="$1"
    check_disk
    printf "%s-[rq10]-[stage]-[start optimizer=%s workers=%d]\n" "$(date "+%F %T")" "$opt" "$workers"
    python -u scripts/exp/less-lora/rq10_dynamic.py --optimizer "$opt" --workers "$workers" 9>&- &
    worker=$!
    wait "$worker"
    worker=
    python -u scripts/exp/less-lora/rq10_report.py --optimizer "$opt" --subset priority8 --seeds 0 1 2 || true
    python -u scripts/exp/less-lora/rq10_report.py --optimizer "$opt" --subset all32 --seeds 0 1 2 || true
    printf "%s-[rq10]-[stage]-[done optimizer=%s]\n" "$(date "+%F %T")" "$opt"
}

# Continuous unattended queue: Pure SGD (direct continuation of RQ6-RQ9) -> AdamW (direct continuation of RQ1)
run_opt sgd
run_opt adamw
