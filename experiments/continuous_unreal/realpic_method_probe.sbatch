#!/bin/bash
#SBATCH --job-name=realpic_probe
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
cd /homes/simondn/VREAL
mkdir -p logs
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python -u experiments/continuous_unreal/benchmark_realpic_methods.py
echo REALPIC_PROBE_OK
