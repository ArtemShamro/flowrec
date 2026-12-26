#!/bin/bash
#SBATCH --job-name=mogfn-fixed-db42
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/mogfn-fixed-repro/logs/run_fixed_%A_%a.out
#SBATCH --error=artifacts/mogfn-fixed-repro/logs/run_fixed_%A_%a.err

# Submit from the repository root after `mkdir -p artifacts/mogfn-fixed-repro/logs`:
#   sbatch artifacts/mogfn-fixed-repro/run_fixed.slurm
#
# Three independent fixed-weight TIGER runs, one per omega. Each invocation
# uses Danil's code with only the DB cell and seed 42.
set -euo pipefail

module purge
module load python/miniconda
conda activate .venv

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
CLONE="$REPO_ROOT/mogfn/flowrec"
ROOT="$CLONE/artifacts/beauty"
cd "$REPO_ROOT"

INDEX="${SLURM_ARRAY_TASK_ID:?}"
OMEGA="$(sed -n "$((INDEX + 1))p" "$PACKAGE_DIR/weights.txt")"
PYTHON="${PYTHON_BIN:-python}"

OUTPUT="$ROOT/fixed/omega-$OMEGA"
mkdir -p "$OUTPUT"
cd "$CLONE"
echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX} omega=${OMEGA}"
echo "repo=$REPO_ROOT"
echo "python=$(command -v "$PYTHON")"
echo "root=$ROOT output=$OUTPUT"
echo "start=$(date -Is)"
"$PYTHON" "$PACKAGE_DIR/run_fixed_one.py" \
    "@$PACKAGE_DIR/fixed_base.args" \
    --fixed-omega "$OMEGA" \
    --root "$ROOT" \
    --output "$OUTPUT" \
    --device cuda
echo "done=$(date -Is)"
