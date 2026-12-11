"""Frozen plan for the nine-dataset Quadratic-UNREAL replication.

Constants and aggregation rules live here so the training jobs, the
trajectory jobs, and the summary share one specification. The primary epsilon
is fixed at 0.10. Nothing in this module reads an accuracy curve.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import stats

from src.vision.disjoint_split import POOL_PER_CLASS, VAL_PER_CLASS

PLAN_ID = "vreal-replication-v1"
PRIMARY_EPSILON = 0.10
EPSILONS = (0.05, 0.10, 0.20, 0.50)
REPLICATES = 4
AL_SEEDS = 5
INITIAL_LABELS = 40
FINAL_LABELS = 200
QUERY_COUNT = FINAL_LABELS - INITIAL_LABELS
MASKED_COMMITTEE = 1024
DENSE_COMMITTEE = 8192
BOOTSTRAP_COMMITTEE = 1024
SMOKE_COMMITTEE = 128
SMOKE_QUERIES = 3
MIN_SEEDS_PER_REPLICATE = 3
MIN_REPLICATES_PER_DATASET = 2
CLASSES = 10
PROTOTYPES_PER_CLASS = 16
LAMBDA = 1e-4
QUAD_TOLERANCE = 1e-4
IDENTITY_TOLERANCE = 1e-5
CHECKPOINT_MIN_SAVE = 0.0

DATASETS = (
    "cifar10",
    "stl10",
    "svhn",
    "fashion_mnist",
    "imagenette",
    "mnist",
    "kmnist",
    "usps",
    "imagewoof",
)
SENSITIVITY_EXCLUDED = ("imagenette", "imagewoof")
HEADS = ("masked", "dense")
METHODS = (
    "random",
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "margin",
    "leverage",
    "quadratic_eps0.05",
    "quadratic_eps0.10",
    "quadratic_eps0.20",
    "quadratic_eps0.50",
)
PRIMARY_METHOD = "quadratic_eps0.10"
PRIMARY_BASELINES = ("random", "ordinary_bootstrap")
SECONDARY_BASELINES = ("anchored_bootstrap", "margin", "leverage")

# ImageNet exposure of the pretrained SqueezeNet 1.0 trunk. This is a
# disclosure, not a filter. The sensitivity analysis drops only the two
# datasets whose training photographs are ImageNet training images.
PRETRAINING = {
    "cifar10": "semantic class names, different photographs",
    "stl10": "semantic class names, different photographs",
    "svhn": "no ImageNet image identity",
    "fashion_mnist": "clothing names, different images",
    "imagenette": "ImageNet training photographs",
    "mnist": "no ImageNet image identity",
    "kmnist": "no ImageNet image identity",
    "usps": "no ImageNet image identity",
    "imagewoof": "ImageNet training photographs",
}

DATA_ROOTS = {
    "cifar10": "data/CIFAR10",
    "stl10": "data/STL10",
    "svhn": "data/SVHN",
    "fashion_mnist": "data/FashionMNIST",
    "imagenette": "data/imagenette2-160",
    "mnist": "data/mnist",
    "kmnist": "data/kmnist",
    "usps": "data/usps",
    "imagewoof": "data/imagewoof2-160",
}

BLOCKED_OUTPUT_PARTS = frozenset(
    {
        "quadratic_pilot",
        "quadratic_mechanism",
        "quadratic_dense",
        "quadratic_trajectories",
        "quadratic_validation",
        "validation",
        "disjoint_cifar10",
        "disjoint_stl10",
    }
)


def stream_seed(*parts: object) -> int:
    """Unsigned 64-bit seed for one named random stream.

    The text prefix keeps these streams away from the frozen study's
    ``quadratic-traj:`` generators and from Python's salted ``hash``.
    """
    text = PLAN_ID + ":" + ":".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:8], "little")


def split_seed(dataset: str, replicate: int) -> int:
    return stream_seed("split", dataset, int(replicate))


def training_seed(dataset: str, replicate: int) -> int:
    """Low 32 bits of the training stream.

    ``numpy.random.seed`` and the trainer's legacy seeding reject integers
    above ``2**32 - 1``. The other streams stay on the full SHA-256 prefix
    because they use ``numpy.random.Generator``.
    """
    return stream_seed("train", dataset, int(replicate)) % (2**32)


def initial_seed(dataset: str, replicate: int, al_seed: int) -> int:
    return stream_seed("initial", dataset, int(replicate), int(al_seed))


def bundle_order_seed(dataset: str, replicate: int) -> int:
    return stream_seed("bundle-order", dataset, int(replicate))


def acquisition_seed(dataset: str, replicate: int, al_seed: int, head: str, method: str) -> int:
    return stream_seed("acquire", dataset, int(replicate), int(al_seed), head, method)


def training_task(task_id: int) -> tuple[str, int]:
    if not 0 <= int(task_id) < len(DATASETS) * REPLICATES:
        raise ValueError(f"training task {task_id} is outside 0..{len(DATASETS) * REPLICATES - 1}")
    task_id = int(task_id)
    return DATASETS[task_id // REPLICATES], task_id % REPLICATES


def trajectory_task(dataset_index: int, task_id: int) -> tuple[str, int, int]:
    if not 0 <= int(dataset_index) < len(DATASETS):
        raise ValueError(f"unknown dataset index {dataset_index}")
    if not 0 <= int(task_id) < REPLICATES * AL_SEEDS:
        raise ValueError(f"trajectory task {task_id} is outside one dataset's seed grid")
    task_id = int(task_id)
    return DATASETS[int(dataset_index)], task_id // AL_SEEDS, task_id % AL_SEEDS


def model_dir(dataset: str, replicate: int) -> str:
    return f"models/replication/{dataset}/replicate{int(replicate)}"


def bundle_path(dataset: str, replicate: int) -> str:
    return (
        "results/study_vision_continuous/quadratic_replication/bundles/"
        f"{dataset}_replicate{int(replicate)}.pt"
    )


def trajectory_dir(dataset: str, replicate: int) -> str:
    return f"results/study_vision_continuous/quadratic_replication/{dataset}/replicate{int(replicate)}"


def assert_writable(path: str) -> None:
    from pathlib import Path

    parts = set(Path(path).resolve().parts)
    blocked = parts & BLOCKED_OUTPUT_PARTS
    if blocked:
        raise RuntimeError(f"refusing to write {path}: blocked path parts {sorted(blocked)}")
    allowed_parts = {
        "quadratic_replication",
        "replication",
        "replication_schedule_sensitivity",
    }
    if not parts & allowed_parts:
        raise RuntimeError(f"refusing to write outside the replication directories: {path}")


def assert_partition(
    parts: Mapping[str, Sequence[int]],
    n_train: int,
    test_indices: Sequence[int],
    n_test: int,
) -> None:
    """The four roles inside one replicate use disjoint images.

    Representation training, checkpoint validation, and the acquisition pool
    partition the official training indices. Evaluation is the entire official
    test split. Equal integers in the two official splits are different images.
    """
    roles = (
        "representation_train",
        "representation_validation",
        "acquisition_pool",
    )
    combined = []
    for name in roles:
        values = [int(index) for index in parts[name]]
        if len(values) != len(set(values)):
            raise ValueError(f"{name} repeats an index")
        combined.extend(values)
    if len(combined) != n_train or set(combined) != set(range(int(n_train))):
        raise ValueError("the official training split is not partitioned by the three training roles")
    test_values = [int(index) for index in test_indices]
    if len(test_values) != int(n_test) or set(test_values) != set(range(int(n_test))):
        raise ValueError("evaluation is not the full official test split")
    pool = parts["acquisition_pool"]
    validation = parts["representation_validation"]
    if len(pool) != CLASSES * POOL_PER_CLASS or len(validation) != CLASSES * VAL_PER_CLASS:
        raise ValueError("pool or validation does not have the frozen per-class size")


def pairwise_overlap(left: Sequence[int], right: Sequence[int]) -> int:
    return len(set(int(index) for index in left) & set(int(index) for index in right))


def expected_pool_overlap(class_counts: Sequence[int], pool_per_class: int = POOL_PER_CLASS) -> float:
    """Expected intersection of two independent pools, summed over classes."""
    return float(sum((pool_per_class ** 2) / int(count) for count in class_counts))


def checkpoint_sort_key(name: str) -> tuple[int, float]:
    """Prefer the trainer's last-only phase, then its recorded validation accuracy.

    The accuracy is the number the trainer wrote into the filename. Pool and
    test accuracy are not part of this key.
    """
    phase = 2 if "last_only" in name else 1 if "project" in name else 0
    accuracy = float(name.rsplit("_", 1)[-1].replace(".pth", ""))
    return phase, accuracy


def holm(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.ones(count)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * float(p_values[int(index)]))
        adjusted[int(index)] = min(running, 1.0)
    return [float(value) for value in adjusted]


def _t_test(values: Sequence[float]) -> dict:
    array = np.asarray(list(values), dtype=float)
    count = int(array.size)
    mean = float(array.mean()) if count else float("nan")
    if count < 2:
        return {
            "mean": mean,
            "n": count,
            "variance": None,
            "se": None,
            "df": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
        }
    variance = float(array.var(ddof=1))
    se = math.sqrt(variance / count)
    df = count - 1
    if se == 0.0:
        p_value = 0.0 if mean != 0.0 else 1.0
        half = 0.0
    else:
        statistic = mean / se
        p_value = float(2 * stats.t.sf(abs(statistic), df))
        half = float(stats.t.ppf(0.975, df)) * se
    return {
        "mean": mean,
        "n": count,
        "variance": variance,
        "se": se,
        "df": df,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p_value": p_value,
    }


def dataset_from_replicates(replicate_means: Sequence[float]) -> dict:
    """t interval on the representation-level means. Seeds are already averaged."""
    summary = _t_test(replicate_means)
    summary["included"] = summary["n"] >= MIN_REPLICATES_PER_DATASET and summary["variance"] is not None
    return summary


def combine_datasets(rows: Sequence[Mapping[str, float]]) -> dict:
    """Equal-weight mean of independent dataset estimates, Satterthwaite t test.

    Each row supplies ``mean``, ``variance`` (of its replicate means), and
    ``n`` replicates. A dataset with fewer than two replicates is not a row.
    """
    if len(rows) < 2:
        return {
            "datasets": len(rows),
            "mean": None,
            "se": None,
            "df": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
            "included": False,
        }
    means = [float(row["mean"]) for row in rows]
    variances = []
    for row in rows:
        count = int(row["n"])
        if count < MIN_REPLICATES_PER_DATASET:
            raise ValueError("a dataset entered the equal-weight mean with fewer than two replicates")
        variances.append(float(row["variance"]) / count)
    dataset_count = len(rows)
    mean = float(sum(means) / dataset_count)
    var_mean = float(sum(variances) / (dataset_count ** 2))
    se = math.sqrt(var_mean)
    denominator = sum(
        (variance ** 2) / (int(row["n"]) - 1) for variance, row in zip(variances, rows)
    )
    if se == 0.0 or denominator == 0.0:
        p_value = 0.0 if mean != 0.0 else 1.0
        df = None
        half = 0.0
    else:
        df = float((sum(variances) ** 2) / denominator)
        statistic = mean / se
        p_value = float(2 * stats.t.sf(abs(statistic), df))
        half = float(stats.t.ppf(0.975, df)) * se
    return {
        "datasets": dataset_count,
        "mean": mean,
        "se": se,
        "df": df,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p_value": p_value,
        "included": True,
    }


def variance_components(seed_deltas: Sequence[Sequence[float]]) -> dict:
    """Method-of-moments split of seed noise and replicate noise.

    ``seed_deltas`` is one list of paired differences per included replicate.
    """
    groups = [np.asarray(list(group), dtype=float) for group in seed_deltas if len(group) >= 2]
    if len(groups) < 2:
        return {"sigma2_seed": None, "sigma2_rep": None, "replicates": len(groups)}
    within = [float(group.var(ddof=1)) for group in groups]
    sigma2_seed = float(np.mean(within))
    replicate_means = np.asarray([float(group.mean()) for group in groups], dtype=float)
    between = float(replicate_means.var(ddof=1))
    harmonic = len(groups) / sum(1.0 / group.size for group in groups)
    sigma2_rep = max(0.0, between - sigma2_seed / harmonic)
    return {
        "sigma2_seed": sigma2_seed,
        "sigma2_rep": sigma2_rep,
        "replicates": len(groups),
    }


def primary_contrasts() -> list[tuple[str, str]]:
    return [(head, baseline) for baseline in PRIMARY_BASELINES for head in HEADS]


def secondary_contrasts() -> list[tuple[str, str]]:
    return [(head, baseline) for baseline in SECONDARY_BASELINES for head in HEADS]


def usable_seed_count(count: int) -> bool:
    return int(count) >= MIN_SEEDS_PER_REPLICATE


def sensitivity_datasets(datasets: Iterable[str]) -> list[str]:
    excluded = set(SENSITIVITY_EXCLUDED)
    return [dataset for dataset in datasets if dataset not in excluded]
