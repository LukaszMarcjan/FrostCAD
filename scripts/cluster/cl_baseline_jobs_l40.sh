#!/usr/bin/env bash
# LSF submission loop for the single continual detectors built from the expert families
# (L40 queue, one job per method, benchmark, backbone and seed). See _run_cl_baseline_body.sh
# and scripts/run_continual_visual_ad_cl.py. Results go to
# $REPO/runs/cl_baselines/<benchmark>/<backbone>/<model>_<strategy>_buf0.2[<tag>]/, the paths that
# paper/gen_tables.py and paper/bwt/compute_bwt.py read.
#
# STFPM naive / replay run with train_mode_on_fit=true (tag _bnfix): with PyTorch Lightning >= 2.2
# a refit after scoring would otherwise train the student in eval mode.
#
#   REPO=/path/to/frozen-expert-pools bash scripts/cluster/cl_baseline_jobs_l40.sh
set -euo pipefail
REPO=${REPO:-$HOME/frozen-expert-pools}
cd "$REPO"
L=${LOG_DIR:-$HOME/logs/lsf}; B=scripts/cluster
mkdir -p "$L"

submit() {  # MODEL STRATEGY BENCH BB OFF [CONFIG_JSON OUT_TAG]
  local NAME=cl_${1}_${2}_${3}_${4}_s${5}${7:-}
  env REPO=$REPO MODEL=$1 STRATEGY=$2 BENCHMARK=$3 BACKBONE=$4 SEED_OFFSET=$5 \
    CONFIG_JSON="${6:-}" OUT_TAG="${7:-}" \
    bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_cl_baseline_l40.bsub
}

for BB in resnet18 efficientnet_b0; do
  for BENCH in mvtec visa mpdd dagm btech; do
    for OFF in 0 1 2; do
      submit padim cl $BENCH $BB $OFF
      submit patchcore cl $BENCH $BB $OFF
      submit cfa cl-full $BENCH $BB $OFF
      submit cfa cl-bounded $BENCH $BB $OFF
      submit fastflow naive $BENCH $BB $OFF
      submit fastflow replay $BENCH $BB $OFF
      submit stfpm naive $BENCH $BB $OFF '{"train_mode_on_fit": true}' _bnfix
      submit stfpm replay $BENCH $BB $OFF '{"train_mode_on_fit": true}' _bnfix
    done
  done
done
