#!/bin/bash
#SBATCH --job-name=realpic_summary
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python -u experiments/continuous_unreal/summarize_realpic_expansion.py --root . --require-complete
echo REALPIC_SUMMARY_JOB_OK
