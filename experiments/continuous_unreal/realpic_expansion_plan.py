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
    "bald_gaussian",
    "breal",
    "coreset",
)
PRIMARY_METHOD = "quadratic_eps0.10"
PRIMARY_BASELINES = ("random", "ordinary_bootstrap")
# Rashomon-BALD is defined and timed. It is not in the launched grid.
# Adding it would repeat the uniform-committee cost under a different score.
DIAGNOSTIC_METHODS = ("bald_rashomon",)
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


def committee_size(head: str) -> int:
    if head == "masked":
        return MASKED_COMMITTEE
    if head == "dense":
        return DENSE_COMMITTEE
    raise ValueError(f"unknown head {head}")
