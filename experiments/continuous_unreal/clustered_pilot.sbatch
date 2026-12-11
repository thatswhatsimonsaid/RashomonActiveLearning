#!/bin/bash
#SBATCH --job-name=vreal_cl_pilot
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-47%12
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/clustered_unreal_pilot_code${PYTHONPATH:+:$PYTHONPATH}"
cd /homes/simondn/clustered_unreal_pilot_code
mkdir -p /homes/simondn/VREAL/logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

python -u experiments/continuous_unreal/run_clustered_pilot.py \
  --root /homes/simondn/VREAL \
  --task "$SLURM_ARRAY_TASK_ID"
echo CLUSTERED_PILOT_OK "$SLURM_ARRAY_TASK_ID"
