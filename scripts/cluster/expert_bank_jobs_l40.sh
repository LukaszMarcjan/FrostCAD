#!/usr/bin/env bash
# LSF submission loop for every expert set of the paper (L40 queue, one job per expert set).
# An expert set is one detector family x one benchmark x one seed; see _run_expert_bank_body.sh
# and scripts/run_expert_bank.py. Results go to $REPO/runs/bank/<benchmark>/<variant>/<family>/offset_<k>.
#
#   main sets:           ResNet-18 and EfficientNet-B0 experts, 5 benchmarks x 5 families x 3 seeds
#   coreset sweep:       PatchCore only, coreset ratio 0.01 / 0.025 / 0.25, MPDD and VisA, 3 seeds
#   update or duplicate: HALVES=1, needs the main ResNet-18 set of the same family and seed
#                        (writes halves_<t>.npz and .done_halves into it), 3 seeds
#   contamination:       CONTAMINATION=0.05 / 0.10, first seed only
#
# A job whose .done / .done_halves marker exists exits at once, so rerunning this script after a
# partial submission only repeats the missing sets. Submit the main sets first; the HALVES jobs
# of a family and seed must start after its main ResNet-18 set has finished.
#
#   REPO=/path/to/frozen-expert-pools bash scripts/cluster/expert_bank_jobs_l40.sh [main|coreset|halves|contam|all]
set -euo pipefail
REPO=${REPO:-$HOME/frozen-expert-pools}
cd "$REPO"
L=${LOG_DIR:-$HOME/logs/lsf}; B=scripts/cluster
mkdir -p "$L"
WHAT=${1:-all}
BENCHES="mvtec visa mpdd dagm btech"
FAMS="padim patchcore cfa fastflow stfpm"

if [ "$WHAT" = main ] || [ "$WHAT" = all ]; then
  for BB in resnet18 efficientnet_b0; do
    for BENCH in $BENCHES; do
      for FAM in $FAMS; do
        for OFF in 0 1 2; do
          NAME=bank_${BENCH}_${BB}_${FAM}_s${OFF}
          env REPO=$REPO FAMILY=$FAM BENCHMARK=$BENCH SEED_OFFSET=$OFF BACKBONE=$BB \
            bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_expert_bank_l40.bsub
        done
      done
    done
  done
fi

if [ "$WHAT" = coreset ] || [ "$WHAT" = all ]; then
  for BENCH in mpdd visa; do
    for R in 0.01 0.025 0.25; do
      for OFF in 0 1 2; do
        NAME=coreset${R}_${BENCH}_s${OFF}
        env REPO=$REPO FAMILY=patchcore BENCHMARK=$BENCH SEED_OFFSET=$OFF BACKBONE=resnet18 CORESET=$R \
          bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_expert_bank_l40.bsub
      done
    done
  done
fi

if [ "$WHAT" = halves ] || [ "$WHAT" = all ]; then
  for BENCH in $BENCHES; do
    for FAM in $FAMS; do
      for OFF in 0 1 2; do
        NAME=halves_${BENCH}_${FAM}_s${OFF}
        env REPO=$REPO FAMILY=$FAM BENCHMARK=$BENCH SEED_OFFSET=$OFF BACKBONE=resnet18 HALVES=1 \
          bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_expert_bank_l40.bsub
      done
    done
  done
fi

if [ "$WHAT" = contam ] || [ "$WHAT" = all ]; then
  for BENCH in $BENCHES; do
    for FAM in $FAMS; do
      for C in 0.05 0.10; do
        NAME=contam${C}_${BENCH}_${FAM}_s0
        env REPO=$REPO FAMILY=$FAM BENCHMARK=$BENCH SEED_OFFSET=0 BACKBONE=resnet18 CONTAMINATION=$C \
          bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_expert_bank_l40.bsub
      done
    done
  done
fi
