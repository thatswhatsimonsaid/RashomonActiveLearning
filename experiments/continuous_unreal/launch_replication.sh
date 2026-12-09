#!/bin/bash
# Submit the replication after the CPU checks have passed.
# One smoke job per dataset depends on that dataset's first replicate.
# That dataset's trajectories depend on all four replicates and on the smoke.

set -euo pipefail
cd /homes/simondn/VREAL
mkdir -p logs results/study_vision_continuous/quadratic_replication
COMMIT="${1:?commit hash required}"

python - <<PY
import json
from pathlib import Path
payload = {
    "plan": "vreal-replication-v1",
    "commit": "${COMMIT}",
    "primary_tests": [
        "masked ε=0.10 minus random",
        "dense ε=0.10 minus random",
        "masked ε=0.10 minus ordinary bootstrap",
        "dense ε=0.10 minus ordinary bootstrap",
    ],
    "holm": "across those four equal-weight dataset means",
    "replicates": 4,
    "active_learning_seeds": 5,
    "datasets": 9,
    "committee": {"masked": 1024, "dense": 8192, "bootstrap": 1024},
    "checkpoint_min_save": 0.0,
    "checkpoint_rule": "last_only phase, then validation accuracy in the filename",
    "technical_failure": "a dataset with fewer than 2 complete replicates, or a replicate with fewer than 3 complete paired seeds, is omitted from the equal-weight mean and reported",
    "continuous_pilot_allowed": False,
}
path = Path("results/study_vision_continuous/quadratic_replication/manifest.json")
path.write_text(json.dumps(payload, indent=2))
print(f"wrote {path}")
PY

TRAIN=$(sbatch --parsable experiments/continuous_unreal/replication_train.sbatch)
echo "TRAIN_ARRAY ${TRAIN}"
DATASETS=(cifar10 stl10 svhn fashion_mnist imagenette mnist kmnist usps imagewoof)
for index in "${!DATASETS[@]}"; do
  dataset="${DATASETS[$index]}"
  first=$((index * 4))
  smoke=$(sbatch --parsable \
    --dependency="afterok:${TRAIN}_${first}" \
    --export=ALL,DATASET="${dataset}" \
    experiments/continuous_unreal/replication_smoke.sbatch)
  dep="afterok:${TRAIN}_${first}:${TRAIN}_$((first + 1)):${TRAIN}_$((first + 2)):${TRAIN}_$((first + 3)):${smoke}"
  traj=$(sbatch --parsable \
    --dependency="${dep}" \
    --export=ALL,DATASET_INDEX="${index}" \
    experiments/continuous_unreal/replication_trajectories.sbatch)
  echo "SMOKE ${dataset} ${smoke}"
  echo "TRAJ ${dataset} ${traj}"
done
