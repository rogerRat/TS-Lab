#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/rage/envs/rage-chronos2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode="$1"
shift
if [[ "$mode" == adam-sgd || "$mode" == followup ]]; then
    export LESS_ADAM_SGD=1
    name=less-lora-v0
else
    name=less-lora
    if [[ -f outputs/less-lora/archive-cleanup.json ]]; then
        printf '%s-[less-lora]-[archive]-[The Adam/Adam batch is archived]
' "$(date '+%F %T')"
        exit 2
    fi
fi
mkdir -p "logs/$name" "outputs/$name"
if [[ "$mode" == smoke ]]; then
    exec python -u scripts/exp/less-lora/calibration.py --smoke "$@"
fi
if [[ "$mode" == raw-early ]]; then
    exec 8>>outputs/less-lora/.raw-audit-early.lock
    flock -xn 8
    export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/less-lora/mps"
    exec python -u scripts/exp/less-lora/raw_linear_audit.py early "$@"
fi
exec 9>>"outputs/$name/.launch.lock"
if [[ "$mode" == formal || "$mode" == dense || "$mode" == tuned || "$mode" == raw-audit || "$mode" == followup ]]; then
    printf '%s-[less-lora]-[queue]-[Waiting for the launch lock]\n' "$(date '+%F %T')"
    flock -x 9
    printf '%s-[less-lora]-[queue]-[Launch lock acquired]\n' "$(date '+%F %T')"
else
    flock -xn 9
fi
export CUDA_MPS_PIPE_DIRECTORY="$PWD/outputs/$name/mps"
export CUDA_MPS_LOG_DIRECTORY="$PWD/logs/$name/mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
worker=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
        kill -TERM "$worker"
        wait "$worker" || true
    fi
    printf 'quit\n' | nvidia-cuda-mps-control 9>&- || true
    if [[ "$mode" == dense || "$mode" == tuned ]]; then
        python -u scripts/exp/less-lora/resource_report.py --label final 9>&- || true
    fi
    exit "$status"
}
nvidia-cuda-mps-control -d 9>&-
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
case "$mode" in
    calibration) script=calibration.py ;;
    pilot|formal) script=pipeline.py; set -- "$mode" "$@" ;;
    dense) script=dense_pipeline.py ;;
    tuned) script=tuned_launch.py ;;
    adam-sgd) script=adam_sgd.py ;;
    followup) script=followup.py ;;
    raw-audit) script=raw_linear_audit.py; set -- raw "$@" ;;
    *) exit 2 ;;
esac
python -u "scripts/exp/less-lora/$script" "$@" 9>&- &
worker=$!
wait "$worker"

