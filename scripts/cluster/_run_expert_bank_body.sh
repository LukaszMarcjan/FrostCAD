#!/bin/bash
# Shared body for run_expert_bank_{l40,h100}.bsub: one expert bank = one detector
# family x one benchmark x one seed. See scripts/run_expert_bank.py.
# Every expert is fitted on 80% of its task's training normals; scores on the
# held-out 20%, on every test image, and own-category maps are stored so the
# routing / calibration / growth policies are evaluated offline.
#
# Env:
#   FAMILY       padim | patchcore | cfa | fastflow | stfpm        (required)
#   BENCHMARK    mpdd | mvtec | visa                               (required)
#   SEED_OFFSET  0, 1, 2 -> seeds 33158374, 1465339467, 1273345680 (default 0)
#   HOLDOUT      held-out fraction of training normals             (default 0.2)
#   RESULTS_ROOT default $REPO/runs/bank
#   CONTAMINATION  fraction of real anomalies moved from test into training (default 0)
#   CORESET      PatchCore coreset ratio (default: model default 0.1)
#   Variants go to their own directory: <backbone>_contam<x> / <backbone>_coreset<r>.
#   HALVES       1 -> fit two experts per task on halves of its fit split instead
#                (duplicate vs. update test); marker .done_halves  (default 0)
# Without bsub:  REPO=$PWD FAMILY=cfa BENCHMARK=mpdd bash <this file>
set -euo pipefail

FAMILY="${FAMILY:?set FAMILY=padim|patchcore|cfa|fastflow|stfpm}"
BENCHMARK="${BENCHMARK:?set BENCHMARK=mpdd|mvtec|visa}"
SEED_OFFSET="${SEED_OFFSET:-0}"
HOLDOUT="${HOLDOUT:-0.2}"
BACKBONE="${BACKBONE:-resnet18}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO/runs/bank}"
HALVES="${HALVES:-0}"
CONTAMINATION="${CONTAMINATION:-0}"
CORESET="${CORESET:-}"
DATASETS_ROOT="${DATASETS_ROOT:-$REPO/data}"

# Same venv resolution as _run_cl_baseline_body.sh.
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

VARIANT="$BACKBONE"; VARIANT_ARGS=()
[ "$CONTAMINATION" != "0" ] && { VARIANT="${VARIANT}_contam${CONTAMINATION}"; VARIANT_ARGS+=(--contamination "$CONTAMINATION"); }
[ -n "$CORESET" ] && { VARIANT="${VARIANT}_coreset${CORESET}"; VARIANT_ARGS+=(--coreset-ratio "$CORESET"); }
# variants: original line kept for reference --
# OUT_DIR="$RESULTS_ROOT/$BENCHMARK/$BACKBONE/$FAMILY/offset_$SEED_OFFSET"
OUT_DIR="$RESULTS_ROOT/$BENCHMARK/$VARIANT/$FAMILY/offset_$SEED_OFFSET"
mkdir -p "$OUT_DIR"
DONE_MARK=".done"; HALVES_ARG=()
[ "$HALVES" = "1" ] && { DONE_MARK=".done_halves"; HALVES_ARG=(--halves); }
if [ -f "$OUT_DIR/$DONE_MARK" ]; then
  echo "bank ($DONE_MARK) already complete in $OUT_DIR, nothing to do"
  exit 0
fi
echo "expert bank  family=$FAMILY benchmark=$BENCHMARK offset=$SEED_OFFSET holdout=$HOLDOUT halves=$HALVES backbone=$BACKBONE"
echo "  host=$(hostname) job=${LSB_JOBID:-?} python=$PYTHON_BIN out=$OUT_DIR"

cd "$REPO"
PYTHONPATH="$REPO/src" \
FEPOOLS_VISUAL_DATASETS_ROOT="$DATASETS_ROOT" \
"$PYTHON_BIN" "$REPO/scripts/run_expert_bank.py" \
  --benchmark "$BENCHMARK" \
  --family "$FAMILY" \
  --seed-offset "$SEED_OFFSET" \
  --master-seed 123 \
  --holdout-fraction "$HOLDOUT" \
  --backbone "$BACKBONE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --device cuda:0 \
  --output-dir "$OUT_DIR" \
  ${HALVES_ARG[@]+"${HALVES_ARG[@]}"} \
  ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"}
