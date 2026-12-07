#!/bin/bash
# Resume the nine-dataset replication without retraining a finished bundle.
# A replicate is retrained only when its bundle file is absent. Smoke is
# submitted for every dataset. Trajectories wait on that dataset's smoke and
# on any retraining it still needs.

set -euo pipefail
cd /homes/simondn/VREAL
source /homes/simondn/VREAL/experiments/study_vision/env.sh
COMMIT="${1:?commit hash required}"
PLAN="results/study_vision_continuous/quadratic_replication/resume_plan.json"

if squeue -u "$USER" -h -o "%.30j" | grep -E "vreal_repl_(train|smoke|traj)" >/dev/null; then
  echo "replication jobs are already queued; refusing to submit a second set" >&2
  squeue -u "$USER" -o "%.18i %.20j %.10T %.20R"
  exit 1
fi

export VREAL_RESUME_COMMIT="$COMMIT"
python - <<'PY'
import json
import os
from pathlib import Path

from experiments.continuous_unreal.replication_plan import (
    DATASETS,
    QUERY_COUNT,
    REPLICATES,
    bundle_path,
)

root = Path(".")
removed = []
for path in (root / "results/study_vision_continuous/quadratic_replication").rglob("seed*.json"):
    payload = json.loads(path.read_text())
    if int(payload.get("query_count", -1)) != QUERY_COUNT:
        path.unlink()
        removed.append(str(path))

missing = []
datasets = {}
for index, dataset in enumerate(DATASETS):
    tasks = []
    for replicate in range(REPLICATES):
        task = index * REPLICATES + replicate
        if not (root / bundle_path(dataset, replicate)).is_file():
            tasks.append(task)
            missing.append(task)
    datasets[dataset] = {"index": index, "missing": tasks}
plan = {
    "commit": os.environ["VREAL_RESUME_COMMIT"],
    "kept_train_array": "6114878",
    "removed_short_trajectories": removed,
    "missing": missing,
    "datasets": datasets,
}
Path("results/study_vision_continuous/quadratic_replication/resume_plan.json").write_text(
    json.dumps(plan, indent=2)
)
lines = []
for dataset in DATASETS:
    row = datasets[dataset]
    missing_text = ",".join(str(task) for task in row["missing"])
    lines.append(f"{dataset}\t{row['index']}\t{missing_text}")
Path("results/study_vision_continuous/quadratic_replication/resume_datasets.tsv").write_text(
    "\n".join(lines) + "\n"
)
manifest_path = Path("results/study_vision_continuous/quadratic_replication/manifest.json")
manifest = json.loads(manifest_path.read_text())
manifest["commit"] = os.environ["VREAL_RESUME_COMMIT"]
manifest["resume"] = {
    "kept_bundles_from_array": "6114878",
    "retrained_tasks": missing,
    "reason": "wandb service timeouts left 11 replicates without a bundle; smoke crashed because a bootstrap draw has no ellipsoid record",
}
manifest_path.write_text(json.dumps(manifest, indent=2))
print(f"missing {','.join(str(task) for task in missing)}")
print(f"removed {len(removed)} short trajectory files")
PY

MISSING="$(python -c "import json; print(','.join(str(task) for task in json.load(open('$PLAN'))['missing']))")"
if [[ -z "$MISSING" ]]; then
  echo "every replicate already has a bundle" >&2
  exit 1
fi
TRAIN="$(sbatch --parsable --array="${MISSING}%4" experiments/continuous_unreal/replication_train.sbatch)"
echo "TRAIN_ARRAY ${TRAIN}"

python - <<PY
import json
from pathlib import Path
path = Path("$PLAN")
payload = json.loads(path.read_text())
payload["train_array"] = "$TRAIN"
path.write_text(json.dumps(payload, indent=2))
PY

while IFS=$'\t' read -r dataset index missing; do
  smoke_dep=()
  traj_ids=()
  if [[ -n "$missing" ]]; then
    IFS=',' read -r -a tasks <<< "$missing"
    for task in "${tasks[@]}"; do
      traj_ids+=("${TRAIN}_${task}")
      if [[ "$task" -eq $((index * 4)) ]]; then
        smoke_dep=(--dependency="afterok:${TRAIN}_${task}")
      fi
    done
  fi
  smoke="$(sbatch --parsable "${smoke_dep[@]}" \
    --export=ALL,DATASET="${dataset}" \
    experiments/continuous_unreal/replication_smoke.sbatch)"
  dep="afterok:${smoke}"
  if [[ ${#traj_ids[@]} -gt 0 ]]; then
    dep="afterok:$(IFS=:; echo "${traj_ids[*]}"):${smoke}"
  fi
  traj="$(sbatch --parsable \
    --dependency="${dep}" \
    --export=ALL,DATASET_INDEX="${index}" \
    experiments/continuous_unreal/replication_trajectories.sbatch)"
  echo "SMOKE ${dataset} ${smoke} DEP ${smoke_dep[*]:-ready}"
  echo "TRAJ ${dataset} ${traj} ${dep}"
done < results/study_vision_continuous/quadratic_replication/resume_datasets.tsv
