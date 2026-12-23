#!/usr/bin/env bash
# Commands of every experiment in the paper, run one after another on one machine.
#
#   bash scripts/reproduce.sh PART
#
# PART is one of the following; the order matters, because later parts read the
# results of earlier ones:
#   experts        expert sets: 5 benchmarks x 5 families x 3 seeds, ResNet-18 and EfficientNet-B0
#   coreset        PatchCore coreset ratios 0.01, 0.025, 0.25 on MPDD and VisA
#   halves         update or duplicate: two experts per product (after experts)
#   contamination  5% and 10% defective training images, first seed
#   baselines      PaDiM CL, PatchCore CL, CFA CL, and FastFlow and STFPM with naive or replay training
#   ucad           UCAD (needs the SAM checkpoint)
#   replaycad      ReplayCAD, reduced protocol (needs the SAM checkpoint)
#   router         router ablation (after experts)
#   gcr            routing rule of GCR on the same experts, all three seeds (after experts and router)
#   evaluate       routing, alarms, masks and growth of every pool (after experts; also reports halves and router)
#   all            everything above
#
# The full set takes many GPU days. These variables select a part of it:
#   BENCHES="mpdd btech"  FAMILIES="padim cfa"  BACKBONES="resnet18"  SEEDS="0"
# Other settings:
#   DRY_RUN=1    print the commands without running them
#   DEVICE       default cuda:0
#   PYTHON       default python
#   SAM_CKPT     default checkpoints/sam_vit_h_4b8939.pth
#   PYCLAD_VISUAL_DATASETS_ROOT   folder of the datasets, default data/
#
# A run whose result exists is skipped, so an interrupted call can be repeated.
# Example, one expert set in a few minutes:
#   BENCHES=mpdd FAMILIES=padim BACKBONES=resnet18 SEEDS=0 bash scripts/reproduce.sh experts
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PART="${1:-}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
DRY_RUN="${DRY_RUN:-0}"
SAM_CKPT="${SAM_CKPT:-checkpoints/sam_vit_h_4b8939.pth}"
BENCHES="${BENCHES:-mvtec visa mpdd dagm btech}"
FAMILIES="${FAMILIES:-padim patchcore cfa fastflow stfpm}"
BACKBONES="${BACKBONES:-resnet18 efficientnet_b0}"
SEEDS="${SEEDS:-0 1 2}"          # offsets in the seed stream of master seed 123
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYCLAD_VISUAL_DATASETS_ROOT="${PYCLAD_VISUAL_DATASETS_ROOT:-$PWD/data}"

run() {
  printf '+'; printf ' %q' "$@"; printf '\n'
  [ "$DRY_RUN" = 1 ] || "$@"
}

has() { case " $1 " in *" $2 "*) return 0 ;; *) return 1 ;; esac; }

seed_of() {  # seed of an offset, for the names of the result files
  case "$1" in
    0) echo 33158374 ;; 1) echo 1465339467 ;; 2) echo 1273345680 ;;
    *) echo "SEEDS takes the offsets 0, 1 and 2, got: $1" >&2; return 1 ;;
  esac
}

completed() {  # DIR OFFSET: true if DIR holds a completed run of this seed
  local seed file
  seed=$(seed_of "$2")
  for file in "$1"/*_seed_"$seed".json; do
    [ -f "$file" ] || continue
    if "$PYTHON" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("run_status", {}).get("state") != "completed")' "$file" 2>/dev/null; then
      echo "exists: $file"
      return 0
    fi
  done
  return 1
}

need_sam() {
  [ "$DRY_RUN" = 1 ] || [ -f "$SAM_CKPT" ] || { echo "SAM checkpoint not found: $SAM_CKPT (see README.md)" >&2; exit 1; }
}

expert_set() {  # BENCHMARK FAMILY BACKBONE OFFSET VARIANT MARKER [extra arguments]
  local bench=$1 family=$2 backbone=$3 offset=$4 variant=$5 marker=$6
  shift 6
  local out="runs/bank/$bench/$variant/$family/offset_$offset"
  if [ -f "$out/$marker" ]; then echo "exists: $out/$marker"; return 0; fi
  run "$PYTHON" scripts/run_expert_bank.py --benchmark "$bench" --family "$family" \
    --seed-offset "$offset" --master-seed 123 --holdout-fraction 0.2 --backbone "$backbone" \
    --epochs 50 --batch-size 32 --device "$DEVICE" --output-dir "$out" "$@"
}

baseline() {  # MODEL STRATEGY BENCHMARK BACKBONE OFFSET TAG [extra arguments]
  local model=$1 strategy=$2 bench=$3 backbone=$4 offset=$5 tag=$6
  shift 6
  local out="runs/cl_baselines/$bench/$backbone/${model}_${strategy}_buf0.2$tag"
  if completed "$out" "$offset"; then return 0; fi
  run "$PYTHON" scripts/run_continual_visual_ad_cl.py --model "$model" --strategy "$strategy" \
    --benchmark "$bench" --backbone "$backbone" --pretrained --batch-size 32 --epochs 50 \
    --n-runs 1 --seed-offset "$offset" --master-seed 123 --replay-buffer-fraction 0.2 \
    --device "$DEVICE" --eval-level both --pixel-threshold-mode train-quantile \
    --pixel-threshold-quantile 0.95 --output-dir "$out" "$@"
}

schedule() {  # one product per task
  case "$1" in mvtec) echo 1x15 ;; visa) echo 1x12 ;; mpdd) echo 1x6 ;; dagm) echo 1x10 ;; btech) echo 1x3 ;; esac
}

single_method() {  # METHOD MODEL BENCHMARK LABEL OFFSET TAG [extra arguments]
  # A pool with one member that every task updates (the growth threshold is never reached).
  local method=$1 model=$2 bench=$3 label=$4 offset=$5 tag=$6
  shift 6
  local out="runs/multi_expert/$bench/$label/$(schedule "$bench")/min_score_grow1e9_v1_asg-round_robin_me-$method${tag}_seed-123"
  if completed "$out" "$offset"; then return 0; fi
  run "$PYTHON" scripts/run_multi_expert_bytes.py --benchmark "$bench" --model "$model" \
    --expert-types "$method" --router min_score --corrections v1 --expert-assignment round_robin \
    --assignment-val-fraction 0.2 --step-schedule "$(schedule "$bench")" --backbone "$label" \
    --pretrained --batch-size 32 --epochs 50 --n-runs 1 --master-seed 123 --seed-offset "$offset" \
    --device "$DEVICE" --eval-level both --pixel-threshold-mode train-quantile \
    --pixel-threshold-quantile 0.95 --log-per-sample-routing --output-dir "$out" \
    --dynamic-growth --growth-threshold 1e9 "$@"
}

part_experts() {
  for backbone in $BACKBONES; do for bench in $BENCHES; do for family in $FAMILIES; do for s in $SEEDS; do
    expert_set "$bench" "$family" "$backbone" "$s" "$backbone" .done
  done; done; done; done
}

part_coreset() {
  has "$FAMILIES" patchcore || return 0
  for bench in mpdd visa; do has "$BENCHES" "$bench" || continue
    for ratio in 0.01 0.025 0.25; do for s in $SEEDS; do
      expert_set "$bench" patchcore resnet18 "$s" "resnet18_coreset$ratio" .done --coreset-ratio "$ratio"
    done; done
  done
}

part_halves() {
  for bench in $BENCHES; do for family in $FAMILIES; do for s in $SEEDS; do
    expert_set "$bench" "$family" resnet18 "$s" resnet18 .done_halves --halves
  done; done; done
}

part_contamination() {
  for bench in $BENCHES; do for family in $FAMILIES; do for share in 0.05 0.10; do
    expert_set "$bench" "$family" resnet18 0 "resnet18_contam$share" .done --contamination "$share"
  done; done; done
}

part_baselines() {
  # STFPM needs train_mode_on_fit: with PyTorch Lightning 2.2 or newer, a refit after scoring
  # would otherwise train the student in eval mode (see README.md).
  local stfpm='{"train_mode_on_fit": true}'
  for backbone in $BACKBONES; do for bench in $BENCHES; do for s in $SEEDS; do
    if has "$FAMILIES" padim; then baseline padim cl "$bench" "$backbone" "$s" ""; fi
    if has "$FAMILIES" patchcore; then baseline patchcore cl "$bench" "$backbone" "$s" ""; fi
    if has "$FAMILIES" cfa; then
      baseline cfa cl-full "$bench" "$backbone" "$s" ""
      baseline cfa cl-bounded "$bench" "$backbone" "$s" ""
    fi
    if has "$FAMILIES" fastflow; then
      baseline fastflow naive "$bench" "$backbone" "$s" ""
      baseline fastflow replay "$bench" "$backbone" "$s" ""
    fi
    if has "$FAMILIES" stfpm; then
      baseline stfpm naive "$bench" "$backbone" "$s" _bnfix --config-json "$stfpm"
      baseline stfpm replay "$bench" "$backbone" "$s" _bnfix --config-json "$stfpm"
    fi
  done; done; done
}

part_ucad() {
  need_sam
  # UCAD keeps its own ViT-B/16; the backbone label only names the result directory.
  local config="{\"ucad\":{\"structure_mode\":\"sam\",\"sam_checkpoint\":\"$SAM_CKPT\",\"sam_model_type\":\"vit_h\"}}"
  local label
  for bench in $BENCHES; do
    case "$bench" in mvtec|visa) label=wide_resnet50_2 ;; *) label=resnet18 ;; esac
    for s in $SEEDS; do
      single_method ucad ucad "$bench" "$label" "$s" "" --config-json "$config"
    done
  done
}

part_replaycad() {
  need_sam
  # Reduced protocol: 2000 compression steps, 10 sampling steps, 100 generated images per product.
  # MVTec AD and DAGM use the mask rule of each product; DAGM is evaluated after the last task only.
  local tag extra
  for bench in $BENCHES; do
    tag=_rclite-c2000-i10-s100; extra=""
    case "$bench" in
      mvtec) tag=${tag}_mstep; extra="--replaycad-mask-keys-by-step" ;;
      dagm) tag=${tag}_mstep_evfinal; extra="--replaycad-mask-keys-by-step --eval-final-only" ;;
    esac
    for s in $SEEDS; do
      # shellcheck disable=SC2086
      single_method replaycad patchcore "$bench" resnet18 "$s" "$tag" \
        --replaycad-mask-backend sam --replaycad-sam-checkpoint "$SAM_CKPT" \
        --replaycad-samples-per-concept 100 --replaycad-compression-steps 2000 \
        --replaycad-inference-steps 10 $extra
    done
  done
}

router_run() {  # OFFSET BENCHMARK...
  local offset=$1; shift
  local out
  out="runs/router_ablation/$(echo "$*" | tr ' ' '+')_resnet18_offset_$offset.json"
  if [ -f "$out" ]; then echo "exists: $out"; return 0; fi
  run mkdir -p runs/router_ablation
  run "$PYTHON" scripts/run_router_ablation.py --benchmarks "$@" --seed-offset "$offset" \
    --backbone resnet18 --bank-root runs/bank --device "$DEVICE" --output "$out"
}

part_router() {
  local joint=1
  for bench in $BENCHES; do for s in $SEEDS; do router_run "$s" "$bench"; done; done
  for bench in mvtec visa mpdd dagm; do has "$BENCHES" "$bench" || joint=0; done
  if [ "$joint" = 1 ]; then for s in $SEEDS; do router_run "$s" mvtec visa mpdd dagm; done; fi
}

part_gcr() {
  local only=""   # all five benchmarks and the joint stream, unless BENCHES selects a part
  for bench in mvtec visa mpdd dagm btech; do has "$BENCHES" "$bench" || only="$BENCHES"; done
  # shellcheck disable=SC2086
  run "$PYTHON" scripts/gcr_router/extract_features.py $only
  # shellcheck disable=SC2086
  run "$PYTHON" scripts/gcr_router/route_and_evaluate.py $only
}

part_evaluate() {
  run "$PYTHON" -m pyclad.analysis.bank_policies --root runs/bank --out runs/evaluation.md
}

PARTS="experts coreset halves contamination baselines ucad replaycad router gcr evaluate"
if [ "$PART" = all ]; then
  for part in $PARTS; do "part_$part"; done
elif [ -n "$PART" ] && has "$PARTS" "$PART"; then
  "part_$PART"
else
  sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p;}' "scripts/reproduce.sh"
  exit 2
fi
