#!/bin/bash
#SBATCH --job-name=exp1-weighted-rewards-smoke
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --time=00:10:00
#SBATCH --mail-user=adshamro@edu.hse.ru
#SBATCH --mail-type=END,FAIL
#SBATCH --output=artifacts/exp1-weighted-rewards/logs/first_series_single_seed/smoke_%j.out
#SBATCH --error=artifacts/exp1-weighted-rewards/logs/first_series_single_seed/smoke_%j.err

# Submit from the repository root:
#   sbatch artifacts/exp1-weighted-rewards/run_smoke.slurm
#
# Check another sweep row with:
#   sbatch --export=ALL,SMOKE_INDEX=6 artifacts/exp1-weighted-rewards/run_smoke.slurm
#
# This job validates the files, Python environment, GPU, datamodule, TIGER
# checkpoint, and SASRec teacher. It does not start training or submit an array.
set -euo pipefail

module purge
module load python/miniconda
conda activate .venv

INDEX="${SMOKE_INDEX:-0}"
PYTHON="${PYTHON_BIN:-python}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} sweep_index=${INDEX}"
echo "python=${PYTHON}"
echo "start=$(date -Is)"
"${PYTHON}" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"${PYTHON}" artifacts/exp1-weighted-rewards/run.py --index "${INDEX}" --mode preflight
"${PYTHON}" artifacts/exp1-weighted-rewards/run.py --index "${INDEX}" --mode validate --device cuda

echo "Smoke validation passed; no training was started."
echo "done=$(date -Is)"
