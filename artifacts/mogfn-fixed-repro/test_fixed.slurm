#!/bin/bash
#SBATCH --job-name=mogfn-fixed-test
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --output=artifacts/mogfn-fixed-repro/logs/test_fixed_%A_%a.out
#SBATCH --error=artifacts/mogfn-fixed-repro/logs/test_fixed_%A_%a.err

# Submit only after the matching run_fixed array has completed:
#   sbatch artifacts/mogfn-fixed-repro/test_fixed.slurm
#
# Each job verifies the completed training directory, reloads the selected
# DB checkpoint for seed 42, and performs the historical 20-beam test generation.
set -euo pipefail

OUTER_ROOT="${FLOWREC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRIPT_DIR="$OUTER_ROOT/artifacts/mogfn-fixed-repro"
CLONE="$OUTER_ROOT/mogfn/flowrec"
ROOT="${MOGFN_ROOT:-$CLONE/artifacts/beauty}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
OMEGA="$(sed -n "$((INDEX + 1))p" "$SCRIPT_DIR/weights.txt")"
if [[ -z "$OMEGA" ]]; then
    echo "No weight at index $INDEX in $SCRIPT_DIR/weights.txt" >&2
    exit 2
fi
TRAINING="fixed/omega-$OMEGA"
if [[ ! -f "$ROOT/$TRAINING/config.json" ]]; then
    echo "Training output not found: $ROOT/$TRAINING/config.json" >&2
    exit 2
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON="$PYTHON_BIN"
elif [[ -x "$OUTER_ROOT/.venv/bin/python" ]]; then
    PYTHON="$OUTER_ROOT/.venv/bin/python"
elif [[ -x "$CLONE/.venv/bin/python" ]]; then
    PYTHON="$CLONE/.venv/bin/python"
else
    PYTHON="python3"
fi

OUTPUT="$ROOT/test-fixed/omega-$OMEGA"
mkdir -p "$OUTPUT"
cd "$CLONE"
echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX} omega=${OMEGA}"
echo "root=$ROOT training=$TRAINING output=$OUTPUT"
echo "start=$(date -Is)"
"$PYTHON" "$SCRIPT_DIR/test_fixed_one.py" \
    --base "$ROOT" \
    --root "$ROOT" \
    --training "$TRAINING" \
    --recommendations-output "$OUTPUT" \
    --device cuda
echo "done=$(date -Is)"
