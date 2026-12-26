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
TRAINING="fixed/omega-$OMEGA"
PYTHON="${PYTHON_BIN:-python}"

OUTPUT="$ROOT/test-fixed/omega-$OMEGA"
mkdir -p "$OUTPUT"
cd "$CLONE"
echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX} omega=${OMEGA}"
echo "repo=$REPO_ROOT"
echo "python=$(command -v "$PYTHON")"
echo "root=$ROOT training=$TRAINING output=$OUTPUT"
echo "start=$(date -Is)"
"$PYTHON" "$PACKAGE_DIR/test_fixed_one.py" \
    --base "$ROOT" \
    --root "$ROOT" \
    --training "$TRAINING" \
    --recommendations-output "$OUTPUT" \
    --device cuda
echo "done=$(date -Is)"
