#!/bin/bash
#SBATCH --job-name=mogfn-fixed
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=artifacts/mogfn-fixed-repro/logs/run_fixed_%A_%a.out
#SBATCH --error=artifacts/mogfn-fixed-repro/logs/run_fixed_%A_%a.err

# Submit from the repository root after `mkdir -p artifacts/mogfn-fixed-repro/logs`:
#   sbatch artifacts/mogfn-fixed-repro/run_fixed.slurm
#
# Five independent fixed-weight TIGER runs, one per omega.  Each invocation
# trains DB and PrefixCE for seeds 42/43/44 because classic_full.py owns the
# full protocol.  The graph for this reproduction uses the DB cell.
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
if [[ ! -d "$ROOT/inputs/beauty" ]]; then
    echo "Prepared Beauty input bundle not found at $ROOT/inputs/beauty" >&2
    echo "Prepare it with scripts.mor_amazon.inputs or copy the prepared bundle." >&2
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

OUTPUT="$ROOT/fixed/omega-$OMEGA"
mkdir -p "$OUTPUT"
cd "$CLONE"
echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX} omega=${OMEGA}"
echo "root=$ROOT output=$OUTPUT"
echo "start=$(date -Is)"
"$PYTHON" -m scripts.beauty_conditional.classic_full \
    "@$SCRIPT_DIR/fixed_base.args" \
    --fixed-omega "$OMEGA" \
    --root "$ROOT" \
    --output "$OUTPUT" \
    --device cuda
echo "done=$(date -Is)"
