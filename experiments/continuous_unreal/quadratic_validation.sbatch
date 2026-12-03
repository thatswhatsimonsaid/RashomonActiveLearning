#!/bin/bash
#SBATCH --job-name=vreal_quadratic_validate
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs results/study_vision_continuous/quadratic_validation
export OMP_NUM_THREADS=4

python -u experiments/continuous_unreal/quadratic_validation.py \
  --bundle results/study_vision_continuous/cifar10/bundle.pt \
  --bundle results/study_vision_continuous/stl10/bundle.pt \
  --output-dir results/study_vision_continuous/quadratic_validation
echo QUADRATIC_VALIDATE_DONE
