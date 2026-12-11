#!/bin/bash
#SBATCH --job-name=vreal_ckpt_bundle
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%3
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/schedule_sensitivity_code:${PYTHONPATH:-}"
cd /homes/simondn/schedule_sensitivity_code
mkdir -p /homes/simondn/VREAL/logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled

mapfile -t ASSIGN < <(python - <<'PY'
import os
from experiments.continuous_unreal.checkpoint_selection import bundle_task

dataset, replicate = bundle_task(int(os.environ["SLURM_ARRAY_TASK_ID"]))
print(dataset)
print(replicate)
PY
)
DATASET="${ASSIGN[0]}"
REPLICATE="${ASSIGN[1]}"

python -u experiments/continuous_unreal/bundle_checkpoint_selection.py \
  --mode bundle \
  --root /homes/simondn/VREAL \
  --dataset "$DATASET" \
  --replicate "$REPLICATE"
