#!/bin/bash
#SBATCH --job-name=vreal_quad_traj
#SBATCH --partition=medium
#SBATCH --array=0-49%10
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$MPLCONFIGDIR"
if [[ "$SLURM_ARRAY_TASK_ID" -lt 25 ]]; then
  DATASET=cifar10
  SEED=$((25 + SLURM_ARRAY_TASK_ID))
else
  DATASET=stl10
  SEED=$((SLURM_ARRAY_TASK_ID))
fi
python -u experiments/continuous_unreal/run_quadratic_trajectories.py --dataset "$DATASET" --mode seed --seed "$SEED"
echo QUADRATIC_TRAJECTORY_TASK_DONE
