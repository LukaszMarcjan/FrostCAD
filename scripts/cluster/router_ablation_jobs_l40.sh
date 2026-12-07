#!/usr/bin/env bash
# LSF submission loop for the router ablation (L40 queue): four benchmarks and the joint stream
# of MVTec AD, VisA, MPDD and DAGM, three seeds, ResNet-18 descriptors. Image AUROC under every
# router is computed from the ResNet-18 expert sets in $REPO/runs/bank, so submit this after
# expert_bank_jobs_l40.sh main has finished. Results: $REPO/runs/router_ablation/*.json.
#
#   REPO=/path/to/frozen-expert-pools bash scripts/cluster/router_ablation_jobs_l40.sh
set -euo pipefail
REPO=${REPO:-$HOME/frozen-expert-pools}
cd "$REPO"
L=${LOG_DIR:-$HOME/logs/lsf}; B=scripts/cluster
mkdir -p "$L"

for BENCHMARKS in mvtec visa mpdd dagm "mvtec visa mpdd dagm"; do
  for OFF in 0 1 2; do
    NAME=router_$(printf '%s' "$BENCHMARKS" | tr ' ' '+')_s${OFF}
    env REPO=$REPO BENCHMARKS="$BENCHMARKS" SEED_OFFSET=$OFF BACKBONE=resnet18 \
      bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_router_ablation_l40.bsub
  done
done
