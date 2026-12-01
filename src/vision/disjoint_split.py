"""Disjoint image splits for representation learning and active learning.

The official training images are divided into three pieces that share no
indices: the images whose labels may train the representation, a validation
slice used only to decide whether a checkpoint is written, and the
active-learning pool. The evaluation images are drawn from the official test
split. Projection is limited to the representation-training images.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

POOL_PER_CLASS = 100
VAL_PER_CLASS = 50
TEST_PER_CLASS = 50


def split_official_train(
    targets: Sequence[int],
    pool_per_class: int = POOL_PER_CLASS,
    val_per_class: int = VAL_PER_CLASS,
    seed: int = 0,
    num_classes: int = 10,
) -> Dict[str, np.ndarray]:
    """Return disjoint representation-train, validation, and pool indices.

    Within each class the permutation is fixed by ``seed``. The first
    ``pool_per_class`` images become the acquisition pool, the next
    ``val_per_class`` images are the checkpoint-selection slice, and the
    remainder may supply supervised representation labels.
    """
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    pool, validation, train = [], [], []
    for class_index in range(num_classes):
        class_ids = np.flatnonzero(labels == class_index)
        if class_ids.size < pool_per_class + val_per_class:
            raise ValueError(
                f"class {class_index} has {class_ids.size} training images, "
                f"which is fewer than the {pool_per_class} pool plus "
                f"{val_per_class} validation images"
            )
        order = rng.permutation(class_ids)
        pool.extend(order[:pool_per_class].tolist())
        validation.extend(order[pool_per_class : pool_per_class + val_per_class].tolist())
        train.extend(order[pool_per_class + val_per_class :].tolist())
    parts = {
        "representation_train": np.asarray(train, dtype=int),
        "representation_validation": np.asarray(validation, dtype=int),
        "acquisition_pool": np.asarray(pool, dtype=int),
    }
    _assert_disjoint(parts)
    return parts


def split_official_test(
    targets: Sequence[int],
    per_class: int = TEST_PER_CLASS,
    seed: int = 1,
    num_classes: int = 10,
) -> np.ndarray:
    """Draw the held-out evaluation images from the official test split."""
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    chosen = []
    for class_index in range(num_classes):
        class_ids = np.flatnonzero(labels == class_index)
        if class_ids.size < per_class:
            raise ValueError(f"class {class_index} has only {class_ids.size} test images")
        chosen.extend(rng.choice(class_ids, size=per_class, replace=False).tolist())
    return np.asarray(chosen, dtype=int)


def _assert_disjoint(parts: Mapping[str, np.ndarray]) -> None:
    seen = set()
    for name, indices in parts.items():
        values = set(int(index) for index in indices)
        if len(values) != len(indices):
            raise ValueError(f"{name} contains a repeated index")
        overlap = seen & values
        if overlap:
            raise ValueError(f"{name} overlaps another split at {sorted(overlap)[:5]}")
        seen.update(values)


def label_budget(parts: Mapping[str, np.ndarray], test_count: int) -> Dict[str, int]:
    """Count labels by the role that is allowed to read them.

    Representation-training labels enter the supervised loss and prototype
    projection. Representation-validation labels are used only to score a
    finished epoch. Acquisition-pool labels are spent later by active
    learning, from the initial 40 up to the pilot cap of 200, and are not
    available to representation training. Test labels are evaluation only.
    """
    return {
        "representation_train_labels": int(len(parts["representation_train"])),
        "representation_validation_labels": int(len(parts["representation_validation"])),
        "acquisition_pool_images": int(len(parts["acquisition_pool"])),
        "pilot_label_start": 40,
        "pilot_label_cap": 200,
        "test_labels": int(test_count),
    }
