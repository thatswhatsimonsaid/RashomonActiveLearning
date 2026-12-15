#!/bin/bash
#SBATCH --job-name=realpic_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-53%4
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export PPNXT_BATCH=95
export PPNXT_MIN_SAVE=0

mapfile -t ASSIGN < <(python - <<'PY'
import os
from experiments.continuous_unreal.realpic_expansion_plan import expansion_model_dir, expansion_training_task
from experiments.continuous_unreal.replication_plan import DATA_ROOTS

dataset, replicate = expansion_training_task(int(os.environ["SLURM_ARRAY_TASK_ID"]))
print(dataset)
print(replicate)
print(DATA_ROOTS[dataset])
print(expansion_model_dir(dataset, replicate))
PY
)
DATASET="${ASSIGN[0]}"
REPLICATE="${ASSIGN[1]}"
DATA_DIR="/homes/simondn/VREAL/${ASSIGN[2]}"
MODEL_DIR="/homes/simondn/VREAL/${ASSIGN[3]}"
export PPNXT_ARTIFACT_DIR="$MODEL_DIR"
mkdir -p "$MODEL_DIR"
BUNDLE="results/study_vision_continuous/realpic_expansion/bundles/${DATASET}_replicate${REPLICATE}.pt"
mkdir -p "$(dirname "$BUNDLE")"

python -u experiments/continuous_unreal/train_replication.py \
  --dataset "$DATASET" \
  --replicate "$REPLICATE" \
  --data-dir "$DATA_DIR" \
  --output-dir "$MODEL_DIR" \
  --image-size 56

python -u experiments/continuous_unreal/prepare_replication_bundle.py \
  --dataset "$DATASET" \
  --replicate "$REPLICATE" \
  --data-dir "$DATA_DIR" \
  --model-dir "$MODEL_DIR" \
  --output "$BUNDLE" \
  --image-size 56
echo REALPIC_TRAIN_BUNDLE_OK "$DATASET" "$REPLICATE"
