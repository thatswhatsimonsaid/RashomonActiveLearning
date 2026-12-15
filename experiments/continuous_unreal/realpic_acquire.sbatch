#!/bin/bash
#SBATCH --job-name=realpic_al
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1
: "${DATASET_INDEX:?}"

python -u experiments/continuous_unreal/run_realpic_expansion.py \
  --root . \
  --dataset-index "$DATASET_INDEX" \
  --task "$SLURM_ARRAY_TASK_ID"
echo REALPIC_ACQUIRE_OK "$DATASET_INDEX" "$SLURM_ARRAY_TASK_ID"
