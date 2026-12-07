#!/bin/bash
# Shared body for run_cl_baseline_{l40,h100}.bsub: one seed of one CL baseline,
# run in the same protocol as the expert-pool runs in runs/multi_expert so the rows of
# the paper's baseline table are comparable:
#   dataset concept order (no shuffling), master seed 123, one seed per job,
#   resnet18, 50 epochs, batch 32, train-quantile 0.95 pixel threshold.
#
# Env:
#   MODEL        padim | patchcore | cfa                 (required)
#   STRATEGY     cl | cl-bounded | cl-full               (default cl)
#                cl-bounded / cl-full exist for cfa only: cl-bounded rebuilds
#                earlier-task banks from the replay buffer, cl-full is the
#                original full-history CFA CL with memory accounting.
#                single-baselines: added -- naive | replay with MODEL=stfpm|fastflow.
#                Without bsub, set REPO and run:  REPO=$PWD MODEL=... bash <this file>
#   BENCHMARK    mpdd | mvtec | visa                     (required)
#   SEED_OFFSET  0, 1, 2 -> seeds 33158374, 1465339467, 1273345680 (default 0)
#   REPLAY_FRACTION  --replay-buffer-fraction (default 0.2, as the replay baselines)
#   RESULTS_ROOT default $REPO/runs/cl_baselines
set -euo pipefail

MODEL="${MODEL:?set MODEL=padim|patchcore|cfa}"
BENCHMARK="${BENCHMARK:?set BENCHMARK=mpdd|mvtec|visa}"
STRATEGY="${STRATEGY:-cl}"
SEED_OFFSET="${SEED_OFFSET:-0}"
REPLAY_FRACTION="${REPLAY_FRACTION:-0.2}"
BACKBONE="${BACKBONE:-resnet18}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO/runs/cl_baselines}"
DATASETS_ROOT="${DATASETS_ROOT:-$REPO/data}"
# train-mode-fix: added -- optional model config overrides and an output-directory tag,
# e.g. CONFIG_JSON='{"train_mode_on_fit": true}' OUT_TAG=_bnfix for STFPM naive / replay.
# Unset, the job runs exactly as before.
CONFIG_JSON="${CONFIG_JSON:-}"
OUT_TAG="${OUT_TAG:-}"
CONFIG_ARGS=()
[ -n "$CONFIG_JSON" ] && CONFIG_ARGS+=(--config-json "$CONFIG_JSON")

case "$STRATEGY" in
  cl) ;;
  cl-bounded|cl-full) [ "$MODEL" = "cfa" ] || { echo "ERROR: $STRATEGY is for MODEL=cfa only" >&2; exit 1; } ;;
  # single-baselines: added -- naive / replay for one detector without a per-task
  # CL variant (stfpm, fastflow): the no-memory lower bound and the replay baseline.
  # padim/patchcore/cfa are refused: the CL runner builds their CL model classes and
  # maps cfa+replay to CFA CL, so the directory label would not match what ran.
  naive|replay) case "$MODEL" in padim|patchcore|cfa) echo "ERROR: STRATEGY=$STRATEGY is for MODEL=stfpm|fastflow" >&2; exit 1 ;; esac ;;
  *) echo "ERROR: unknown STRATEGY=$STRATEGY" >&2; exit 1 ;;
esac

# venv: original lines kept for reference --
# for candidate in "${VENV_ACTIVATE:-}" "$HOME/.virtualenvs/frozen-expert-pools/bin/activate" "$REPO/.venv/bin/activate"; do
#   if [ -n "$candidate" ] && [ -f "$candidate" ]; then source "$candidate"; break; fi
# done
# PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
# These missed $REPO/bin (the venv the pool jobs use) and fell back to the
# cluster's system Python 3.6, so the first wave exited within two seconds.
# Same resolution order as _run_multi_expert_body.sh, plus a loud version check.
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
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 9) else 1)' 2>/dev/null; then
  echo "ERROR: Python >= 3.9 is required; got $("$PYTHON_BIN" --version 2>&1) at $PYTHON_BIN" >&2
  echo "       Set VENV_ACTIVATE or PYTHON_BIN to the venv the pool jobs use." >&2
  exit 1
fi
echo "  python: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# train-mode-fix: original line kept for reference --
# OUT_DIR="$RESULTS_ROOT/$BENCHMARK/$BACKBONE/${MODEL}_${STRATEGY}_buf${REPLAY_FRACTION}"
OUT_DIR="$RESULTS_ROOT/$BENCHMARK/$BACKBONE/${MODEL}_${STRATEGY}_buf${REPLAY_FRACTION}${OUT_TAG}"
mkdir -p "$OUT_DIR" "$HOME/logs/lsf"

# Skip a seed whose result is already complete, so a resubmitted loop never
# overwrites finished work.
SEED=$("$PYTHON_BIN" -c "import numpy as np; print(int(np.random.default_rng(123).integers(0, 2**31-1, $((SEED_OFFSET+1)))[-1]))")
DONE=$("$PYTHON_BIN" - "$OUT_DIR" "$SEED" <<'PY'
import glob, json, sys
out, seed = sys.argv[1], sys.argv[2]
for f in glob.glob(f"{out}/*_seed_{seed}.json"):
    try:
        if json.load(open(f)).get("run_status", {}).get("state") == "completed":
            print("yes"); break
    except Exception:
        pass
PY
)
if [ "$DONE" = "yes" ]; then
  echo "seed $SEED already completed in $OUT_DIR, nothing to do"
  exit 0
fi

echo "CL baseline  model=$MODEL strategy=$STRATEGY benchmark=$BENCHMARK seed=$SEED (offset $SEED_OFFSET)"
echo "  host=$(hostname) job=${LSB_JOBID:-?} out=$OUT_DIR"

PYTHONPATH="$REPO/src" \
FEPOOLS_VISUAL_DATASETS_ROOT="$DATASETS_ROOT" \
"$PYTHON_BIN" "$REPO/scripts/run_continual_visual_ad_cl.py" \
  --model "$MODEL" \
  --strategy "$STRATEGY" \
  --benchmark "$BENCHMARK" \
  --backbone "$BACKBONE" \
  --pretrained \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --n-runs 1 \
  --seed-offset "$SEED_OFFSET" \
  --master-seed 123 \
  --replay-buffer-fraction "$REPLAY_FRACTION" \
  --device cuda:0 \
  --eval-level both \
  --pixel-threshold-mode train-quantile \
  --pixel-threshold-quantile 0.95 \
  --output-dir "$OUT_DIR" \
  ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"}
