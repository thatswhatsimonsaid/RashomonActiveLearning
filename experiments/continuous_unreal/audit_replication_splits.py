"""Record within-replicate disjointness and cross-replicate overlap for all nine datasets.

This audit reads labels only. It does not train a representation and it does
not score a test image.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.replication_plan import (
    DATASETS,
    DATA_ROOTS,
    PRETRAINING,
    REPLICATES,
    assert_partition,
    assert_writable,
    expected_pool_overlap,
    pairwise_overlap,
    split_seed,
    training_seed,
)
from experiments.continuous_unreal.train_replication import _targets, open_split
from src.vision.disjoint_split import label_budget, split_official_train


def class_counts(targets: np.ndarray) -> list[int]:
    counts = Counter(int(label) for label in targets)
    return [int(counts[class_index]) for class_index in range(10)]


def main() -> None:
    root = Path(".")
    destination = root / "results/study_vision_continuous/quadratic_replication/split_audit.json"
    assert_writable(str(destination))
    report = {"plan": "vreal-replication-v1", "datasets": {}}
    for dataset in DATASETS:
        data_dir = str(root / DATA_ROOTS[dataset])
        train = open_split(dataset, data_dir, "train", transform=None)
        test = open_split(dataset, data_dir, "test", transform=None)
        train_targets = _targets(train)
        test_targets = _targets(test)
        train_counts = class_counts(train_targets)
        if min(train_counts) < 150:
            raise RuntimeError(f"{dataset} class counts {train_counts} cannot support the frozen split")
        replicates = []
        pools = []
        trains = []
        for replicate in range(REPLICATES):
            parts = split_official_train(train_targets, seed=split_seed(dataset, replicate))
            test_indices = np.arange(test_targets.shape[0], dtype=int)
            assert_partition(parts, train_targets.shape[0], test_indices, test_targets.shape[0])
            pools.append(parts["acquisition_pool"])
            trains.append(parts["representation_train"])
            budget = label_budget(parts, int(test_indices.shape[0]))
            replicates.append(
                {
                    "replicate": replicate,
                    "split_seed": split_seed(dataset, replicate),
                    "train_seed": training_seed(dataset, replicate),
                    "representation_train_labels": budget["representation_train_labels"],
                    "representation_validation_labels": budget["representation_validation_labels"],
                    "acquisition_pool_images": budget["acquisition_pool_images"],
                    "active_learning_budget": "40 to 200, separate from representation supervision",
                    "test_images": budget["test_labels"],
                }
            )
        if len({tuple(pool.tolist()) for pool in pools}) != REPLICATES:
            raise RuntimeError(f"{dataset} replicates did not draw distinct acquisition pools")
        if len({row["train_seed"] for row in replicates}) != REPLICATES:
            raise RuntimeError(f"{dataset} training seeds are not distinct")
        if any(row["train_seed"] == row["split_seed"] for row in replicates):
            raise RuntimeError(f"{dataset} split stream and training stream collided")
        pairwise = []
        for left in range(REPLICATES):
            for right in range(left + 1, REPLICATES):
                pairwise.append(
                    {
                        "replicates": [left, right],
                        "pool_intersection": pairwise_overlap(pools[left], pools[right]),
                        "representation_train_intersection": pairwise_overlap(trains[left], trains[right]),
                    }
                )
        report["datasets"][dataset] = {
            "pretraining": PRETRAINING[dataset],
            "train_class_counts": train_counts,
            "test_class_counts": class_counts(test_targets),
            "expected_pairwise_pool_overlap": expected_pool_overlap(train_counts),
            "replicates": replicates,
            "pairwise": pairwise,
            "within_replicate_disjoint": True,
        }
        print(
            f"audit {dataset} representation_labels={replicates[0]['representation_train_labels']} "
            f"test={replicates[0]['test_images']} "
            f"pool_overlap={pairwise[0]['pool_intersection']}",
            flush=True,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(f"wrote {destination}", flush=True)
    print("REPLICATION_SPLIT_AUDIT_OK", flush=True)


if __name__ == "__main__":
    main()
