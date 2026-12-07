#!/usr/bin/env bash
# LSF submission loop for the standalone UCAD and ReplayCAD runs (single continual detectors).
# Each runs as a one-member pool that always updates its member (--dynamic-growth with a growth
# threshold of 1e9), through scripts/run_multi_expert_bytes.py, so the output also records the
# bytes of the model state. Output directories are those that paper/gen_tables.py reads:
#   $REPO/runs/multi_expert/<benchmark>/<backbone label>/1x<T>/min_score_grow1e9_v1_asg-round_robin_me-<method>..._seed-123
# The backbone label only names the directory: the runner drops --backbone for UCAD and
# ReplayCAD, which keep their own networks. The labels below are those of the runs in the paper.
#
# Both methods need the SAM ViT-H checkpoint (sam_vit_h_4b8939.pth). ReplayCAD runs the reduced
# protocol (2000 compression steps, 10 sampling steps, 100 generated images per task). On MVTec AD
# and DAGM, ReplayCAD is run with the per-product mask policy keyed to step names; see
# replaycad_maskfix_jobs_l40.sh. The H100 wrapper (run_multi_expert_h100.bsub) takes the same
# variables; long ReplayCAD runs need it or the 48 h limit of the L40 wrapper.
#
#   REPO=/path/to/frozen-expert-pools SAM_CKPT=/path/to/sam_vit_h_4b8939.pth \
#     bash scripts/cluster/ucad_replaycad_jobs_l40.sh [ucad|replaycad|all]
set -euo pipefail
REPO=${REPO:-$HOME/frozen-expert-pools}
cd "$REPO"
L=${LOG_DIR:-$HOME/logs/lsf}; B=scripts/cluster
mkdir -p "$L"
SAM_CKPT=${SAM_CKPT:-$REPO/checkpoints/sam_vit_h_4b8939.pth}
[ -f "$SAM_CKPT" ] || { echo "SAM checkpoint not found: $SAM_CKPT" >&2; exit 1; }
WHAT=${1:-all}

if [ "$WHAT" = ucad ] || [ "$WHAT" = all ]; then
  for spec in mvtec:1x15:wide_resnet50_2 visa:1x12:wide_resnet50_2 mpdd:1x6:resnet18 dagm:1x10:resnet18 btech:1x3:resnet18; do
    IFS=: read -r BENCH SCHED BB <<< "$spec"
    for OFF in 0 1 2; do
      NAME=ucad_${BENCH}_s${OFF}
      env REPO=$REPO RUNNER=scripts/run_multi_expert_bytes.py \
        BENCHMARK=$BENCH STEP_SCHEDULE=$SCHED BACKBONE=$BB \
        EXPERT_TYPES=ucad ROUTER=min_score CORRECTIONS=v1 \
        DYNAMIC_GROWTH=1 GROWTH_THRESHOLD=1e9 MASTER_SEED=123 N_RUNS=1 SEED_OFFSET=$OFF \
        CONFIG_JSON="{\"ucad\":{\"structure_mode\":\"sam\",\"sam_checkpoint\":\"$SAM_CKPT\",\"sam_model_type\":\"vit_h\"}}" \
        bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_multi_expert_l40.bsub
    done
  done
fi

if [ "$WHAT" = replaycad ] || [ "$WHAT" = all ]; then
  for spec in visa:1x12 mpdd:1x6 btech:1x3; do
    IFS=: read -r BENCH SCHED <<< "$spec"
    for OFF in 0 1 2; do
      NAME=replaycad_${BENCH}_s${OFF}
      env REPO=$REPO RUNNER=scripts/run_multi_expert_bytes.py \
        BENCHMARK=$BENCH STEP_SCHEDULE=$SCHED BACKBONE=resnet18 \
        EXPERT_TYPES=replaycad ROUTER=min_score CORRECTIONS=v1 \
        DYNAMIC_GROWTH=1 GROWTH_THRESHOLD=1e9 MASTER_SEED=123 N_RUNS=1 SEED_OFFSET=$OFF \
        REPLAYCAD_MASK_BACKEND=sam REPLAYCAD_SAM_CHECKPOINT=$SAM_CKPT \
        REPLAYCAD_COMPRESSION_STEPS=2000 REPLAYCAD_INFERENCE_STEPS=10 REPLAYCAD_SAMPLES_PER_CONCEPT=100 \
        bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_multi_expert_l40.bsub
    done
  done
  REPO=$REPO SAM_CKPT=$SAM_CKPT bash $B/replaycad_maskfix_jobs_l40.sh
fi
