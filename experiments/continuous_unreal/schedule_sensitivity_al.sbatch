#!/bin/bash
#SBATCH --job-name=vreal_sched40_al
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-11%6
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/schedule_sensitivity_code:${PYTHONPATH:-}"
cd /homes/simondn/schedule_sensitivity_code
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

python -u experiments/continuous_unreal/run_schedule_sensitivity.py \
  --mode seed \
  --root /homes/simondn/VREAL \
  --task "$SLURM_ARRAY_TASK_ID"

python -u experiments/continuous_unreal/run_schedule_sensitivity.py \
  --mode diversity \
  --root /homes/simondn/VREAL \
  --task "$SLURM_ARRAY_TASK_ID"

# Geometry is one file per replicate. Only the first active-learning seed writes it.
RUN_GEOMETRY=$(python - <<'PY'
import os
from experiments.continuous_unreal.schedule_sensitivity import sensitivity_al_task

_dataset, _replicate, al_seed = sensitivity_al_task(int(os.environ["SLURM_ARRAY_TASK_ID"]))
print("yes" if al_seed == 0 else "no")
PY
)
if [[ "$RUN_GEOMETRY" == "yes" ]]; then
  python -u experiments/continuous_unreal/run_schedule_sensitivity.py \
    --mode geometry \
    --root /homes/simondn/VREAL \
    --task "$SLURM_ARRAY_TASK_ID"
fi
echo SENSITIVITY_AL_OK "$SLURM_ARRAY_TASK_ID"
