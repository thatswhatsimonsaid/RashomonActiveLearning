#!/bin/bash
#SBATCH --job-name=vreal_repl_traj
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-19%2
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
: "${DATASET_INDEX:?}"

python -u experiments/continuous_unreal/run_quadratic_replication.py \
  --mode seed \
  --root . \
  --dataset-index "$DATASET_INDEX" \
  --task "$SLURM_ARRAY_TASK_ID"
echo REPLICATION_TRAJECTORY_OK "$DATASET_INDEX" "$SLURM_ARRAY_TASK_ID"
