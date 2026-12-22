#!/bin/bash
#SBATCH --job-name=exp2-curriculum-ablations
#SBATCH --array=0-39
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=07:00:00
#SBATCH --output=artifacts/exp2-curriculum_ablations/logs/exp2-curriculum_ablations/%A_%a.out
#SBATCH --error=artifacts/exp2-curriculum_ablations/logs/exp2-curriculum_ablations/%A_%a.err

# Submit from the repository root:
#   sbatch artifacts/exp2-curriculum_ablations/run_array.slurm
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

"${PYTHON}" artifacts/exp2-curriculum_ablations/run.py --index "${INDEX}" --mode preflight
"${PYTHON}" artifacts/exp2-curriculum_ablations/run.py --index "${INDEX}" --mode train --device cuda --tag "${TAG}"

echo "done=$(date -Is)"
