#!/bin/bash
# Shared body for the multi-expert jobs. Sourced by the L40 and H100 bsub
# wrappers so the experiment logic exists once and the only difference between
# them is the resource request.
#
# Required: BENCHMARK, STEP_SCHEDULE
# Optional: ROUTER (min_score) CORRECTIONS (v1) EXPERT_TYPES (all five)
#           BACKBONE (resnet18) MASTER_SEED (123) EXPERT_ASSIGNMENT (best)
#           RESULTS_ROOT DEVICE EPOCHS BATCH_SIZE EVAL_LEVEL
set -euo pipefail

: "${BENCHMARK:?set BENCHMARK, e.g. visa}"
: "${STEP_SCHEDULE:?set STEP_SCHEDULE, e.g. 1x12}"

if [ -z "${REPO:-}" ]; then
  if [ -f "$PWD/scripts/run_multi_expert_v2.py" ]; then REPO="$PWD"; else REPO="$HOME/frozen-expert-pools"; fi
fi

ROUTER="${ROUTER:-min_score}"
DETERMINISTIC="${DETERMINISTIC:-0}"       # --deterministic (changes numbers; off)
SEED_OFFSET="${SEED_OFFSET:-0}"            # skip the first N seeds of the stream
CORRECTIONS="${CORRECTIONS:-v1}"
EXPERT_TYPES="${EXPERT_TYPES:-padim,patchcore,cfa,fastflow,stfpm}"
BACKBONE="${BACKBONE:-resnet18}"
MASTER_SEED="${MASTER_SEED:-123}"
EXPERT_ASSIGNMENT="${EXPERT_ASSIGNMENT:-best}"
ASSIGNMENT_VAL_FRACTION="${ASSIGNMENT_VAL_FRACTION:-0.2}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EVAL_LEVEL="${EVAL_LEVEL:-both}"
DEVICE="${DEVICE:-cuda:0}"
N_RUNS="${N_RUNS:-1}"

# ── allocation axis (the EXTEND branch) ───────────────────────────────────
# A continual method in the pool is only coherent with one of these; the runner
# refuses the combination otherwise rather than reporting a number under a
# method name that did not run.
DYNAMIC_GROWTH="${DYNAMIC_GROWTH:-0}"
CUMULATIVE_CL="${CUMULATIVE_CL:-0}"
GROWTH_THRESHOLD="${GROWTH_THRESHOLD:-0.0}"
# ── smoke-test knobs: leave empty for a full run ──────────────────────────
CATEGORIES="${CATEGORIES:-}"
MAX_TRAIN="${MAX_TRAIN:-}"
MAX_TEST="${MAX_TEST:-}"
# ReplayCAD needs a mask source; 'full-frame' is documented as smoke-only.
REPLAYCAD_MASK_BACKEND="${REPLAYCAD_MASK_BACKEND:-}"
REPLAYCAD_SAM_CHECKPOINT="${REPLAYCAD_SAM_CHECKPOINT:-}"
REPLAYCAD_SAMPLES_PER_CONCEPT="${REPLAYCAD_SAMPLES_PER_CONCEPT:-}"
# replaycad-lite: added -- the two dominant costs had no passthrough, so a reduced
# protocol could not be expressed from a job script. Unset means the paper preset.
REPLAYCAD_COMPRESSION_STEPS="${REPLAYCAD_COMPRESSION_STEPS:-}"
REPLAYCAD_INFERENCE_STEPS="${REPLAYCAD_INFERENCE_STEPS:-}"
# mask-step-alias / eval-final-only: added -- both default to 0, so a job that does
# not set them runs exactly as before (same arguments, same output directory).
REPLAYCAD_MASK_KEYS_BY_STEP="${REPLAYCAD_MASK_KEYS_BY_STEP:-0}"  # --replaycad-mask-keys-by-step
EVAL_FINAL_ONLY="${EVAL_FINAL_ONLY:-0}"                          # --eval-final-only
# Raw model-config overrides. UCAD needs this to be real UCAD: its structure_mode
# defaults to "none", which the model's own docstring calls the CPM-only
# ablation. Fields a given model does not have are ignored with a warning, so a
# UCAD-specific override is harmless to the other families in the pool.
CONFIG_JSON="${CONFIG_JSON:-}"

EXTRA_ARGS=()
[ "$DYNAMIC_GROWTH" = "1" ] && EXTRA_ARGS+=(--dynamic-growth --growth-threshold "$GROWTH_THRESHOLD")
[ "$CUMULATIVE_CL" = "1" ] && EXTRA_ARGS+=(--cumulative-cl)
[ -n "$CATEGORIES" ] && EXTRA_ARGS+=(--categories $CATEGORIES)
[ -n "$MAX_TRAIN" ] && EXTRA_ARGS+=(--max-train "$MAX_TRAIN")
[ -n "$MAX_TEST" ] && EXTRA_ARGS+=(--max-test "$MAX_TEST")
[ -n "$REPLAYCAD_MASK_BACKEND" ] && EXTRA_ARGS+=(--replaycad-mask-backend "$REPLAYCAD_MASK_BACKEND")
[ -n "$REPLAYCAD_SAM_CHECKPOINT" ] && EXTRA_ARGS+=(--replaycad-sam-checkpoint "$REPLAYCAD_SAM_CHECKPOINT")
[ -n "$REPLAYCAD_SAMPLES_PER_CONCEPT" ] && EXTRA_ARGS+=(--replaycad-samples-per-concept "$REPLAYCAD_SAMPLES_PER_CONCEPT")
# replaycad-lite: added --
[ -n "$REPLAYCAD_COMPRESSION_STEPS" ] && EXTRA_ARGS+=(--replaycad-compression-steps "$REPLAYCAD_COMPRESSION_STEPS")
[ -n "$REPLAYCAD_INFERENCE_STEPS" ] && EXTRA_ARGS+=(--replaycad-inference-steps "$REPLAYCAD_INFERENCE_STEPS")
# mask-step-alias / eval-final-only: added --
[ "$REPLAYCAD_MASK_KEYS_BY_STEP" = "1" ] && EXTRA_ARGS+=(--replaycad-mask-keys-by-step)
[ "$EVAL_FINAL_ONLY" = "1" ] && EXTRA_ARGS+=(--eval-final-only)
[ -n "$CONFIG_JSON" ] && EXTRA_ARGS+=(--config-json "$CONFIG_JSON")
[ "$DETERMINISTIC" = "1" ] && EXTRA_ARGS+=(--deterministic)
[ "$SEED_OFFSET" != "0" ] && EXTRA_ARGS+=(--seed-offset "$SEED_OFFSET")

if [ "$DYNAMIC_GROWTH" = "1" ] && [ "$CUMULATIVE_CL" = "1" ]; then
  echo "ERROR: DYNAMIC_GROWTH and CUMULATIVE_CL are mutually exclusive." >&2
  exit 1
fi

# --expert-assignment best is refused by the runner together with an extend
# policy (it is a naive-mode search), so there is no valid reading of the
# combination to preserve. Defaulting it away here turns a job that would die on
# the compute node into one that starts.
if { [ "$DYNAMIC_GROWTH" = "1" ] || [ "$CUMULATIVE_CL" = "1" ]; } && [ "$EXPERT_ASSIGNMENT" = "best" ]; then
  echo "NOTE: extend policy active -> EXPERT_ASSIGNMENT best is not supported; using round_robin." >&2
  EXPERT_ASSIGNMENT="round_robin"
fi

case "$BACKBONE" in
  rn18|resnet18) BACKBONE_ARG="resnet18" ;;
  wr50|wide_resnet50_2) BACKBONE_ARG="wide_resnet50_2" ;;
  # light-backbone: added -- both have return nodes in backbones.py and builders in
  # all five detector families.
  mnv2|mobilenet_v2) BACKBONE_ARG="mobilenet_v2" ;;
  effb0|efficientnet_b0) BACKBONE_ARG="efficientnet_b0" ;;
  *) echo "ERROR: unknown BACKBONE='$BACKBONE'" >&2; exit 1 ;;
esac

RESULTS_ROOT="${RESULTS_ROOT:-$REPO/runs/multi_expert}"
TYPES_TAG=$(printf '%s' "$EXPERT_TYPES" | tr ',' '-')
POLICY="base"
[ "$DYNAMIC_GROWTH" = "1" ] && POLICY="grow${GROWTH_THRESHOLD}"
[ "$CUMULATIVE_CL" = "1" ] && POLICY="cumul"
ROUTER_TAG="$ROUTER"
# replaycad-lite: added -- a reduced ReplayCAD protocol must not share a directory
# with the paper preset, or one silently overwrites the other.
RC_TAG=""
if [ -n "$REPLAYCAD_COMPRESSION_STEPS$REPLAYCAD_INFERENCE_STEPS$REPLAYCAD_SAMPLES_PER_CONCEPT" ]; then
  RC_TAG="_rclite-c${REPLAYCAD_COMPRESSION_STEPS:-p}-i${REPLAYCAD_INFERENCE_STEPS:-p}-s${REPLAYCAD_SAMPLES_PER_CONCEPT:-p}"
fi
# mask-step-alias / eval-final-only: added -- runs with either flag get their own
# directory, so they never overwrite or mix with the runs made without it.
[ "$REPLAYCAD_MASK_KEYS_BY_STEP" = "1" ] && RC_TAG="${RC_TAG}_mstep"
[ "$EVAL_FINAL_ONLY" = "1" ] && RC_TAG="${RC_TAG}_evfinal"
# replaycad-lite: original line kept for reference --
# OUTPUT_DIR="$RESULTS_ROOT/$BENCHMARK/$BACKBONE_ARG/$STEP_SCHEDULE/${ROUTER_TAG}_${POLICY}_${CORRECTIONS}_asg-${EXPERT_ASSIGNMENT}_me-${TYPES_TAG}_seed-${MASTER_SEED}"
OUTPUT_DIR="$RESULTS_ROOT/$BENCHMARK/$BACKBONE_ARG/$STEP_SCHEDULE/${ROUTER_TAG}_${POLICY}_${CORRECTIONS}_asg-${EXPERT_ASSIGNMENT}_me-${TYPES_TAG}${RC_TAG}_seed-${MASTER_SEED}"
DATASETS_ROOT="${DATASETS_ROOT:-$REPO/data}"
mkdir -p "$OUTPUT_DIR" "$HOME/logs/lsf"
# Clear markers from any previous attempt so they always describe THIS run.
# A stale .failed left in place makes a healthy in-progress job look broken to
# anything that reads the directory.
rm -f "$OUTPUT_DIR/.failed" "$OUTPUT_DIR/.done"

record_failure() {
  exit_code=$?
  if [ "$exit_code" -ne 0 ]; then
    printf 'exit_code=%s\nfinished_at=%s\njob_id=%s\n' \
      "$exit_code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LSB_JOBID:-unknown}" > "$OUTPUT_DIR/.failed"
  fi
}
trap record_failure EXIT

if [ -z "${VENV_ACTIVATE:-}" ]; then
  for candidate in "$HOME/.virtualenvs/frozen-expert-pools/bin/activate" "$REPO/bin/activate" "$REPO/.venv/bin/activate"; do
    [ -f "$candidate" ] && { VENV_ACTIVATE="$candidate"; break; }
  done
fi
if [ -n "${VENV_ACTIVATE:-}" ] && [ -f "$VENV_ACTIVATE" ]; then
  # shellcheck disable=SC1090
  source "$VENV_ACTIVATE"
fi

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "$REPO/bin/python" ]; then PYTHON_BIN="$REPO/bin/python"
  elif [ -x "$REPO/.venv/bin/python" ]; then PYTHON_BIN="$REPO/.venv/bin/python"
  elif [ -x "$HOME/.virtualenvs/frozen-expert-pools/bin/python" ]; then PYTHON_BIN="$HOME/.virtualenvs/frozen-expert-pools/bin/python"
  else PYTHON_BIN="$(command -v python3 || command -v python)"; fi
fi

# Fail loudly rather than degrading to a Python that cannot run this code. The
# fallback chain above ends at the system python3, which on this cluster is 3.6:
# it cannot even parse `from __future__ import annotations`, so a silent fallback
# turns a missing venv into six confusing job failures.
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 9) else 1)' 2>/dev/null; then
  echo "ERROR: Python >= 3.9 is required; got $("$PYTHON_BIN" --version 2>&1) at $PYTHON_BIN" >&2
  echo "       No usable virtualenv was found. Set one explicitly, e.g.:" >&2
  echo "         export VENV_ACTIVATE=\$REPO/.venv/bin/activate" >&2
  echo "       or   export PYTHON_BIN=\$REPO/.venv/bin/python" >&2
  echo "       Searched: \${VENV_ACTIVATE:-<none>}, \$REPO/bin, \$REPO/.venv, \$HOME/.virtualenvs/frozen-expert-pools" >&2
  exit 1
fi

# Assert that `import fepools` resolves inside THIS repo. A venv shared with
# another checkout may carry an editable install (pip install -e .), and a PEP 660
# editable install registers a meta path finder - those run BEFORE sys.path, so
# they beat PYTHONPATH. Without this check the job would import the other
# checkout's code, produce plausible numbers, and let an equivalence-check pass certify code
# that never ran.
RESOLVED=$(cd "$REPO" && PYTHONPATH="$REPO/src" "$PYTHON_BIN" -c 'import fepools; print(fepools.__file__)' 2>&1) || {
  echo "ERROR: could not import fepools with $PYTHON_BIN" >&2
  echo "$RESOLVED" >&2
  exit 1
}
case "$RESOLVED" in
  "$REPO"/*) echo "  fepools resolves to: $RESOLVED" ;;
  *)
    echo "ERROR: fepools resolves OUTSIDE this repo:" >&2
    echo "         $RESOLVED" >&2
    echo "       expected something under $REPO" >&2
    echo "       The venv at $PYTHON_BIN most likely holds an editable install of" >&2
    echo "       another checkout, whose meta path finder overrides PYTHONPATH." >&2
    echo "       Fix with one of:" >&2
    echo "         $PYTHON_BIN -m pip uninstall -y fepools   # keeps PYTHONPATH authoritative" >&2
    echo "         or build a separate venv for this repo" >&2
    exit 1
    ;;
esac


export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

echo "multi-expert: $BENCHMARK $STEP_SCHEDULE  router=$ROUTER corrections=$CORRECTIONS"
echo "  experts:  $EXPERT_TYPES  (assignment=$EXPERT_ASSIGNMENT)"
echo "  backbone: $BACKBONE_ARG   seed=$MASTER_SEED   policy=$POLICY"
[ ${#EXTRA_ARGS[@]} -gt 0 ] && echo "  extra:    ${EXTRA_ARGS[*]}"
echo "  output:   $OUTPUT_DIR"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "$REPO"
# NOTE: no --strategy flag here. The runner REJECTS the value "multi_expert"
# and injects --strategy naive itself; "multi_expert" is a label it sets after
# parsing, for output filenames. (Same defect as the one fixed in
# reproduce_run_command.py, which was fixed there and not swept for elsewhere -
# it then killed 13 jobs from this script.)
#
# And a comment must never go INSIDE this command: the preceding line ends in a
# backslash, so the continuation joins it to the comment and the comment eats
# the rest of the invocation. That is how the first fix for the above broke it
# down to "--benchmark visa" and nothing else.
# bytes: original command line kept for reference --
#   "$PYTHON_BIN" scripts/run_multi_expert_v2.py \
# RUNNER selects a drop-in wrapper with the same arguments (e.g. run_multi_expert_bytes.py,
# which adds byte accounting); unset means the original runner.
# solo-replaycad: added -- --model was the first pool type, original argument kept for
# reference:   --model "${EXPERT_TYPES%%,*}"
# argparse accepts detector models only, and replaycad is a strategy over PatchCore
# (the expert factory maps the pool type to (patchcore, replaycad) by itself), so a
# pool that starts with replaycad passes its model. Every other first type is unchanged.
FIRST_EXPERT_TYPE="${EXPERT_TYPES%%,*}"
case "$FIRST_EXPERT_TYPE" in
  replaycad) MODEL_ARG="patchcore" ;;
  *) MODEL_ARG="$FIRST_EXPERT_TYPE" ;;
esac
PYTHONPATH="$REPO/src" FEPOOLS_VISUAL_DATASETS_ROOT="$DATASETS_ROOT" \
"$PYTHON_BIN" "${RUNNER:-scripts/run_multi_expert_v2.py}" \
  --benchmark "$BENCHMARK" \
  --model "$MODEL_ARG" \
  --expert-types "$EXPERT_TYPES" \
  --router "$ROUTER" \
  --corrections "$CORRECTIONS" \
  --expert-assignment "$EXPERT_ASSIGNMENT" \
  --assignment-val-fraction "$ASSIGNMENT_VAL_FRACTION" \
  --step-schedule "$STEP_SCHEDULE" \
  --backbone "$BACKBONE_ARG" \
  --pretrained \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --n-runs "$N_RUNS" \
  --master-seed "$MASTER_SEED" \
  --device "$DEVICE" \
  --eval-level "$EVAL_LEVEL" \
  --pixel-threshold-mode train-quantile \
  --pixel-threshold-quantile 0.95 \
  --log-per-sample-routing \
  --output-dir "$OUTPUT_DIR" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

: > "$OUTPUT_DIR/.done.tmp"
mv "$OUTPUT_DIR/.done.tmp" "$OUTPUT_DIR/.done"
[ ! -f "$OUTPUT_DIR/.failed" ] || mv "$OUTPUT_DIR/.failed" "$OUTPUT_DIR/.failed.previous"
trap - EXIT
echo "done -> $OUTPUT_DIR/.done"
