#!/bin/bash
#SBATCH --job-name=vreal_quadratic_pilot
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs results/study_vision_continuous/quadratic_pilot
export OMP_NUM_THREADS=4

DATASETS=(cifar10 stl10)
DATASET="${DATASETS[$((SLURM_ARRAY_TASK_ID / 5))]}"
SEED="$((SLURM_ARRAY_TASK_ID % 5))"

python -u experiments/continuous_unreal/run_quadratic_pilot.py \
  --bundle "results/study_vision_continuous/${DATASET}/bundle.pt" \
  --output-dir "results/study_vision_continuous/quadratic_pilot/${DATASET}" \
  --seed "${SEED}"
echo QUADRATIC_PILOT_DONE
