#!/bin/bash
#SBATCH --job-name=vreal_sched40_train
#SBATCH --partition=gpu
#SBATCH --exclude=cls-cmp-gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-5%6
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/schedule_sensitivity_code:${PYTHONPATH:-}"
# The VREAL checkout also contains an experiments package. Running from that
# directory would hide this code. Data and outputs stay under VREAL via --root.
cd /homes/simondn/schedule_sensitivity_code
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export PPNXT_BATCH=95
export PPNXT_PROJECT_BATCH=75
export PPNXT_VAL_BATCH=95
export PPNXT_MIN_SAVE=0

mapfile -t ASSIGN < <(python - <<'PY'
import os
from experiments.continuous_unreal.replication_plan import DATA_ROOTS
from experiments.continuous_unreal.schedule_sensitivity import (
    sensitivity_bundle_path,
    sensitivity_model_dir,
    sensitivity_train_task,
)

dataset, replicate = sensitivity_train_task(int(os.environ["SLURM_ARRAY_TASK_ID"]))
print(dataset)
print(replicate)
print(DATA_ROOTS[dataset])
print(sensitivity_model_dir(dataset, replicate))
print(sensitivity_bundle_path(dataset, replicate))
PY
)
if [[ ${#ASSIGN[@]} -ne 5 ]]; then
  echo "could not map SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
DATASET="${ASSIGN[0]}"
REPLICATE="${ASSIGN[1]}"
DATA_DIR="/homes/simondn/VREAL/${ASSIGN[2]}"
MODEL_DIR="/homes/simondn/VREAL/${ASSIGN[3]}"
BUNDLE="/homes/simondn/VREAL/${ASSIGN[4]}"
export PPNXT_ARTIFACT_DIR="$MODEL_DIR"
mkdir -p "$MODEL_DIR" "$(dirname "$BUNDLE")"

python -u experiments/continuous_unreal/train_schedule_sensitivity.py \
  --dataset "$DATASET" \
  --replicate "$REPLICATE" \
  --data-dir "$DATA_DIR" \
  --output-dir "$MODEL_DIR" \
  --root /homes/simondn/VREAL

if [[ ! -s "$BUNDLE" ]]; then
  python -u experiments/continuous_unreal/prepare_replication_bundle.py \
    --dataset "$DATASET" \
    --replicate "$REPLICATE" \
    --data-dir "$DATA_DIR" \
    --model-dir "$MODEL_DIR" \
    --output "$BUNDLE" \
    --image-size 56
fi
echo SENSITIVITY_TRAIN_BUNDLE_OK "$DATASET" "$REPLICATE"
