#!/bin/bash
# Shared body for run_router_ablation_{l40,h100}.bsub: one router ablation =
# one benchmark (or one cross-dataset stream) x one seed x one router backbone.
# See scripts/run_router_ablation.py.
#
# Env:
#   BENCHMARKS   "mpdd" | "mvtec" | "visa" | "dagm" | "mvtec visa mpdd dagm" (stream)  (required)
#   SEED_OFFSET  0, 1, 2 -> seeds 33158374, 1465339467, 1273345680 (default 0)
#   BACKBONE     router features: resnet18 | resnet50 | wide_resnet50_2 (default resnet18)
#   BANK_ROOT    expert banks used for image AUROC (default $REPO/runs/bank)
#   RESULTS_ROOT default $REPO/runs/router_ablation
# Without bsub:  REPO=$PWD BENCHMARKS=mpdd bash <this file>
set -euo pipefail

BENCHMARKS="${BENCHMARKS:?set BENCHMARKS, e.g. mpdd or \"mvtec visa mpdd dagm\"}"
SEED_OFFSET="${SEED_OFFSET:-0}"
BACKBONE="${BACKBONE:-resnet18}"
BANK_ROOT="${BANK_ROOT:-$REPO/runs/bank}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO/runs/router_ablation}"
DATASETS_ROOT="${DATASETS_ROOT:-$REPO/data}"

# Same venv resolution as _run_expert_bank_body.sh.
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
  exit 1
fi

TAG=$(printf '%s' "$BENCHMARKS" | tr ' ' '+')
OUT="$RESULTS_ROOT/${TAG}_${BACKBONE}_offset_${SEED_OFFSET}.json"
mkdir -p "$RESULTS_ROOT"
if [ -f "$OUT" ]; then
  echo "router ablation already done: $OUT"
  exit 0
fi
echo "router ablation  benchmarks=$BENCHMARKS backbone=$BACKBONE offset=$SEED_OFFSET"
echo "  host=$(hostname) job=${LSB_JOBID:-?} python=$PYTHON_BIN out=$OUT"

cd "$REPO"
# shellcheck disable=SC2086
PYTHONPATH="$REPO/src" \
FEPOOLS_VISUAL_DATASETS_ROOT="$DATASETS_ROOT" \
"$PYTHON_BIN" "$REPO/scripts/run_router_ablation.py" \
  --benchmarks $BENCHMARKS \
  --seed-offset "$SEED_OFFSET" \
  --backbone "$BACKBONE" \
  --bank-root "$BANK_ROOT" \
  --device cuda:0 \
  --output "$OUT"
