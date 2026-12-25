#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
launch=scripts/exp/less-lora/launch_rq6.sh
for workers in 1 4 8 12; do
    bash "$launch" benchmark --kind projection --label "projection-${workers}x8"         --windows 1536 --gradient-workers "$workers" --gradient-batch 8
done
for workers in 4 8; do
    bash "$launch" benchmark --kind projection --label "projection-${workers}x16"         --windows 1536 --gradient-workers "$workers" --gradient-batch 16
done
bash "$launch" benchmark --kind lr --label lr --steps 80
for workers in 4 8 12; do
    bash "$launch" benchmark --kind training --label "training-$workers" --workers "$workers" --steps 40
done
