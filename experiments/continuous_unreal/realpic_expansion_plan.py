"""Locked constants for the expanded REALPIC design.

This module is the design. It does not read a learning curve. The seed count
was chosen from the locked variance components and the measured cost, before
any expanded trajectory existed. It is not a parameter to be revised after
those trajectories are scored.
"""

from __future__ import annotations

from pathlib import Path

PLAN_ID = "vreal-replication-v1"
EXPANSION_ID = "realpic-expansion-v1"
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
REPLICATES = 10
AL_SEEDS = 10
LOCKED_REPLICATES = 4
LOCKED_AL_SEEDS = 5
INITIAL_LABELS = 40
LOCKED_FINAL_LABELS = 200
FINAL_LABELS = 500
QUERY_COUNT = FINAL_LABELS - INITIAL_LABELS
AULC_WINDOWS = ((40, 100), (40, 200), (200, 500), (40, 500))
MILESTONES = (0.50, 0.70, 0.80, 0.90)
PRIMARY_EPSILON = 0.10
EPSILONS = (0.05, 0.10, 0.20, 0.50)
MASKED_COMMITTEE = 1024
DENSE_COMMITTEE = 8192
BOOTSTRAP_COMMITTEE = 1024
BREAL_MODE_SQUARED_RADIUS = 1.0
BALD_TEMPERATURE = 1.0
HEADS = ("masked", "dense")
ORIGINAL_METHODS = (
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
NEW_METHODS = (
    "gaussian_qbc",
    "gaussian_head_bald",
    "rashomon_bald",
    "breal",
    "coreset",
)
METHOD_LABELS = {
    "random": "Random",
    "ordinary_bootstrap": "Ordinary bootstrap",
    "anchored_bootstrap": "Anchored bootstrap",
    "margin": "Margin",
    "leverage": "Leverage",
    "quadratic_eps0.05": "Quadratic ε = 0.05",
    "quadratic_eps0.10": "Quadratic ε = 0.10",
    "quadratic_eps0.20": "Quadratic ε = 0.20",
    "quadratic_eps0.50": "Quadratic ε = 0.50",
    "gaussian_qbc": "Gaussian QBC",
    "gaussian_head_bald": "Gaussian-head BALD",
    "rashomon_bald": "Rashomon-BALD",
    "breal": "Continuous BREAL",
    "coreset": "Core-set",
}
PRIMARY_METHOD = "quadratic_eps0.10"
PRIMARY_BASELINES = ("random", "ordinary_bootstrap")
SECONDARY_BASELINES = ("anchored_bootstrap", "margin", "leverage")
# 501 is the code for a milestone that was not reached by label 500.
# It is a restricted-horizon convention, not a count of labels that were acquired.
HORIZON_SENTINEL = FINAL_LABELS + 1
HORIZON_SENTINEL_MEANING = (
    "501 means the accuracy milestone was not attained by label 500. "
    "It is not an observed labeling requirement and it is not a 501st label."
)
DIVERSITY_LABELS = (40, 100, 200, 350, 500)
RUNTIME_CONFIGURATION = {
    "partition": "medium",
    "cpus_per_task": 4,
    "torch_threads": 4,
    "memory_gb": 16,
    "masked_committee": MASKED_COMMITTEE,
    "dense_committee": DENSE_COMMITTEE,
    "bootstrap_committee": BOOTSTRAP_COMMITTEE,
}
OUTPUT_ROOT = Path("results/study_vision_continuous/realpic_expansion")
MODEL_ROOT = Path("models/realpic_expansion")
LOCKED_RESULT_PARTS = frozenset(
    {
        "quadratic_replication",
        "replication",
        "replication_schedule_sensitivity",
    }
)


def expansion_seed_decision() -> dict:
    """The recorded reason for 10 seeds rather than 25.

    The numbers are the model standard errors, in percentage points, of the
    equal-weight masked-minus-random accuracy area, computed from the locked
    variance components. They are not estimates from the expansion.
    """
    return {
        "chosen_seeds": AL_SEEDS,
        "rejected_seeds": 25,
        "replicates": REPLICATES,
        "locked_pairs_per_dataset": LOCKED_REPLICATES * LOCKED_AL_SEEDS,
        "chosen_pairs_per_dataset": REPLICATES * AL_SEEDS,
        "rejected_pairs_per_dataset": REPLICATES * 25,
        "model_se_pp": {
            "4x5": 0.137,
            "10x5": 0.086,
            "10x10": 0.074,
            "4x25": 0.104,
            "10x25": 0.066,
        },
        "rule": (
            "Ten representations and ten seeds. Chosen because the move from "
            "ten to twenty-five seeds changes the model standard error from "
            "0.074 to 0.066 percentage points while multiplying the pairs by "
            "2.5, and because seeds do not increase the dataset t degrees of "
            "freedom. This choice is fixed before any expanded test accuracy."
        ),
    }


def assert_expansion_path(path: str) -> None:
    """Refuse the locked result directories and require the expansion root."""
    parts = set(Path(path).resolve().parts)
    blocked = parts & LOCKED_RESULT_PARTS
    if blocked:
        raise RuntimeError(f"refusing to write into a locked directory: {path}")
    if "realpic_expansion" not in parts:
        raise RuntimeError(f"refusing to write outside realpic_expansion: {path}")


def launched_methods() -> tuple[str, ...]:
    """Fourteen rules. The order is the order a seed-job runs them."""
    return ORIGINAL_METHODS + NEW_METHODS


def new_method_contrasts() -> tuple[tuple[str, str], ...]:
    """Ten tests: ε = 0.10 minus each added rule, on each head.

    A positive difference means ε = 0.10 has the larger 40-to-500 accuracy
    area. This sign matches the primary family. The family was fixed before
    any expanded test accuracy, including the addition of Rashomon-BALD.
    """
    return tuple((head, method) for method in NEW_METHODS for head in HEADS)


def expansion_training_task(task_id: int) -> tuple[str, int]:
    """Replicates 4 through 9. The locked replicates 0 through 3 are not retrained."""
    width = REPLICATES - LOCKED_REPLICATES
    if not 0 <= int(task_id) < len(DATASETS) * width:
        raise ValueError(f"expansion training task {task_id} is outside 0..{len(DATASETS) * width - 1}")
    task_id = int(task_id)
    return DATASETS[task_id // width], LOCKED_REPLICATES + task_id % width


def expansion_trajectory_task(dataset_index: int, task_id: int) -> tuple[str, int, int]:
    if not 0 <= int(dataset_index) < len(DATASETS):
        raise ValueError(f"unknown dataset index {dataset_index}")
    if not 0 <= int(task_id) < REPLICATES * AL_SEEDS:
        raise ValueError(f"trajectory task {task_id} is outside 0..{REPLICATES * AL_SEEDS - 1}")
    task_id = int(task_id)
    return DATASETS[int(dataset_index)], task_id // AL_SEEDS, task_id % AL_SEEDS


def expansion_model_dir(dataset: str, replicate: int) -> str:
    return f"models/realpic_expansion/{dataset}/replicate{int(replicate)}"


def expansion_bundle_path(dataset: str, replicate: int) -> str:
    return (
        "results/study_vision_continuous/realpic_expansion/bundles/"
        f"{dataset}_replicate{int(replicate)}.pt"
    )


def expansion_trajectory_dir(dataset: str, replicate: int) -> str:
    return f"results/study_vision_continuous/realpic_expansion/{dataset}/replicate{int(replicate)}"


def committee_size(head: str, method: str | None = None) -> int:
    """Members drawn for one query. Pointwise rules and core-set draw none."""
    if method in {"ordinary_bootstrap", "anchored_bootstrap"}:
        return BOOTSTRAP_COMMITTEE
    if method in {"random", "margin", "leverage", "coreset"}:
        return 0
    if head == "masked":
        return MASKED_COMMITTEE
    if head == "dense":
        return DENSE_COMMITTEE
    raise ValueError(f"unknown head {head}")
