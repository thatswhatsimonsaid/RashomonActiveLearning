#!/bin/bash
#SBATCH --job-name=vreal_quadratic_dense
#SBATCH --partition=medium
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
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
DATASETS=(cifar10 stl10)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
python -u experiments/continuous_unreal/run_quadratic_dense.py --dataset "$DATASET"
echo QUADRATIC_DENSE_DONE
