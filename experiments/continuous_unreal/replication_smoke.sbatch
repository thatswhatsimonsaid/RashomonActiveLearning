#!/bin/bash
#SBATCH --job-name=vreal_repl_smoke
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID}"
: "${DATASET:?}"

python -u experiments/continuous_unreal/run_quadratic_replication.py \
  --mode smoke \
  --root . \
  --dataset "$DATASET"
echo REPLICATION_SMOKE_JOB_OK "$DATASET"
