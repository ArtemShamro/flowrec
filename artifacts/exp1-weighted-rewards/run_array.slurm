#!/bin/bash
#SBATCH --job-name=exp1-weighted-rewards
#SBATCH --array=0-29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=07:00:00
#SBATCH --output=artifacts/exp1-weighted-rewards/logs/first_series_single_seed/%A_%a.out
#SBATCH --error=artifacts/exp1-weighted-rewards/logs/first_series_single_seed/%A_%a.err

# Submit from the repository root:
#   sbatch artifacts/exp1-weighted-rewards/run_array.slurm
#
# Each array element resolves one row from sweep.json and runs one complete
# training job. The Python environment must already be active on the cluster.
set -euo pipefail

module purge
module load python/miniconda

conda activate .venv

INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required for an array job}"
TAG="slurm-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
PYTHON="${PYTHON_BIN:-python}"

echo "host=$(hostname) job=${SLURM_JOB_ID} array_index=${INDEX}"
echo "repo=$(pwd)"
echo "python=$(command -v "${PYTHON}")"
echo "start=$(date -Is)"
"${PYTHON}" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"${PYTHON}" artifacts/exp1-weighted-rewards/run.py --index "${INDEX}" --mode preflight
"${PYTHON}" artifacts/exp1-weighted-rewards/run.py --index "${INDEX}" --mode train --device cuda --tag "${TAG}"

echo "done=$(date -Is)"
