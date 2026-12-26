#!/bin/bash
#SBATCH --job-name=exp1-weighted-rewards
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=03:00:00

# Submit through the fixed helper (it reads the grid from sweep.json):
#   python artifacts/exp1-weighted-rewards/submit.py
#
# The helper supplies --array and the series-specific output/error paths.
# Direct sbatch submission is possible, but then --array must be supplied by
# hand. Each array element resolves one row and runs one complete job.
set -euo pipefail

module purge
module load python/miniconda

conda activate .venv

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${FLOWREC_REPO_ROOT:-$(cd "$PACKAGE_DIR/../.." && pwd)}"
cd "$REPO_ROOT"

INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required for an array job}"
TAG="slurm-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
PYTHON="${PYTHON_BIN:-python}"

echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX}"
echo "repo=$(pwd)"
echo "python=$(command -v "${PYTHON}")"
echo "start=$(date -Is)"
"${PYTHON}" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"${PYTHON}" "$PACKAGE_DIR/run.py" --index "${INDEX}" --mode preflight
"${PYTHON}" "$PACKAGE_DIR/run.py" --index "${INDEX}" --mode train --device cuda --tag "${TAG}"

echo "done=$(date -Is)"
