#!/bin/bash
#SBATCH --job-name=vreal_ckpt_al
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%6
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/schedule_sensitivity_code:${PYTHONPATH:-}"
cd /homes/simondn/schedule_sensitivity_code
mkdir -p /homes/simondn/VREAL/logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

python -u experiments/continuous_unreal/run_checkpoint_selection.py \
  --mode seed \
  --root /homes/simondn/VREAL \
  --task "$SLURM_ARRAY_TASK_ID"

python -u experiments/continuous_unreal/run_checkpoint_selection.py \
  --mode diversity \
  --root /homes/simondn/VREAL \
  --task "$SLURM_ARRAY_TASK_ID"

echo CHECKPOINT_AL_OK "$SLURM_ARRAY_TASK_ID"
