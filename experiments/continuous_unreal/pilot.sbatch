#!/bin/bash
#SBATCH --job-name=vreal_unreal_pilot
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%A_%a.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%A_%a.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs results/study_vision_continuous/pilot
export OMP_NUM_THREADS=4

: "${DATASET:?}"

python -u experiments/continuous_unreal/run_pilot.py \
  --bundle "results/study_vision_continuous/${DATASET}/bundle.pt" \
  --decision results/study_vision_continuous/validation/decision.json \
  --output-dir results/study_vision_continuous/pilot \
  --seed "${SLURM_ARRAY_TASK_ID}"
echo PILOT_DONE
