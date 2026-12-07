#!/usr/bin/env bash
# ReplayCAD (reduced) standalone runs for the paper, redone with the
# per-product mask policy reaching the step names (--replaycad-mask-keys-by-step).
#
# Why: the pool runner hands ReplayCAD "step_k" names, so the preset's mask policy
# (keyed by product name) never applied. DAGM Class8 (= step_8), for which SAM
# returns no automatic mask, aborted all three DAGM seeds at task 9 of 10, and the
# MVTec AD runs used SAM "area" masks for carpet, grid, leather, tile, wood
# (preset: full frame) and metal_nut, screw (preset: corner background).
# VisA, MPDD and BTech have no per-product policy and are not rerun.
#
# Same runner as the earlier runs (run_multi_expert_bytes.py: run_multi_expert_v2.py plus
# the state_bytes_callback block) and the same arguments otherwise (2000 compression steps, 10 sampling
# steps, 100 samples per task, SAM ViT-H, seeds 123 + offset 0/1/2). DAGM also
# evaluates only after the last task (--eval-final-only): with an evaluation after
# every task it needs ~55-60 h, past the ~49 h wall-time limit. MVTec AD keeps the
# evaluation after every task (~26 h on L40 before).
#
# Output directories end in _mstep (and _mstep_evfinal for DAGM), next to the old
# runs, which stay untouched. One job per benchmark and seed; L40 queue.
#
#   REPO=/path/to/frozen-expert-pools SAM_CKPT=/path/to/sam_vit_h_4b8939.pth bash scripts/cluster/replaycad_maskfix_jobs_l40.sh
set -euo pipefail
REPO=${REPO:-$HOME/frozen-expert-pools}
cd "$REPO"
L=${LOG_DIR:-$HOME/logs/lsf}; B=scripts/cluster
mkdir -p "$L"
SAM_CKPT=${SAM_CKPT:-$REPO/checkpoints/sam_vit_h_4b8939.pth}
[ -f "$SAM_CKPT" ] || { echo "SAM checkpoint not found: $SAM_CKPT" >&2; exit 1; }

for spec in mvtec:1x15:0 dagm:1x10:1; do
  IFS=: read -r BENCH SCHED EVFINAL <<< "$spec"
  for OFF in 0 1 2; do
    NAME=rcmask_${BENCH}_s${OFF}
    env REPO=$REPO RUNNER=scripts/run_multi_expert_bytes.py \
      BENCHMARK=$BENCH STEP_SCHEDULE=$SCHED BACKBONE=resnet18 \
      EXPERT_TYPES=replaycad ROUTER=min_score CORRECTIONS=v1 \
      DYNAMIC_GROWTH=1 GROWTH_THRESHOLD=1e9 MASTER_SEED=123 N_RUNS=1 SEED_OFFSET=$OFF \
      REPLAYCAD_MASK_BACKEND=sam REPLAYCAD_SAM_CHECKPOINT=$SAM_CKPT \
      REPLAYCAD_COMPRESSION_STEPS=2000 REPLAYCAD_INFERENCE_STEPS=10 REPLAYCAD_SAMPLES_PER_CONCEPT=100 \
      REPLAYCAD_MASK_KEYS_BY_STEP=1 EVAL_FINAL_ONLY=$EVFINAL \
      bsub -J $NAME -o $L/${NAME}_%J.out -e $L/${NAME}_%J.err < $B/run_multi_expert_l40.bsub
  done
done
