#!/bin/bash
#SBATCH --job-name=vreal_proto_audit
#SBATCH --partition=medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/simondn/VREAL/logs/%x_%j.out
#SBATCH --error=/homes/simondn/VREAL/logs/%x_%j.err

set -euo pipefail
source /homes/simondn/VREAL/experiments/study_vision/env.sh
export PYTHONPATH="/homes/simondn/clustered_unreal_pilot_code${PYTHONPATH:+:$PYTHONPATH}"
cd /homes/simondn/clustered_unreal_pilot_code
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

python -u experiments/continuous_unreal/audit_protopnet_provenance.py \
  --root /homes/simondn/VREAL \
  --output /homes/simondn/VREAL/results/study_vision_continuous/quadratic_replication/clustered_pilot/protopnet_audit.json
echo PROTOPNET_AUDIT_OK
