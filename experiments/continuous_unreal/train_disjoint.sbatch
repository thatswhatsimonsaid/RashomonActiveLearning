#!/bin/bash
#SBATCH --job-name=vreal_disjoint
#SBATCH --partition=gpu
#SBATCH --exclude=cls-cmp-gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs "$MODEL_DIR" "$RESULT_DIR"
export PPNXT_ARTIFACT_DIR="$MODEL_DIR"
export PPNXT_BATCH=95
export OMP_NUM_THREADS=4

: "${DATASET:?}"
: "${DATA_DIR:?}"
: "${MODEL_DIR:?}"
: "${RESULT_DIR:?}"

python -u experiments/continuous_unreal/train_disjoint.py \
  --dataset "$DATASET" \
  --data-dir "$DATA_DIR" \
  --output-dir "$MODEL_DIR" \
  --image-size 56

python -u experiments/continuous_unreal/prepare_bundle.py \
  --dataset "$DATASET" \
  --data-dir "$DATA_DIR" \
  --model-dir "$MODEL_DIR" \
  --output "$RESULT_DIR/bundle.pt" \
  --image-size 56
echo DISJOINT_DONE
