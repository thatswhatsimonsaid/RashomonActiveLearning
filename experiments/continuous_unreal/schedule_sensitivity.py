"""Specification for the 40-epoch representation-training sensitivity.

The contrast was fixed before these accuracies existed. This module records
the schedule, the output locations, and the nested average. It does not train
a network or read a trajectory.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

SENSITIVITY_DATASETS = ("kmnist", "cifar10", "imagewoof")
SENSITIVITY_REPLICATES = (0, 1)
SENSITIVITY_AL_SEEDS = (0, 1)
SENSITIVITY_METHODS = (
    "random",
    "ordinary_bootstrap",
    "margin",
    "quadratic_eps0.10",
)
SENSITIVITY_BASELINES = ("random", "ordinary_bootstrap", "margin")
PRIMARY_BASELINE = "random"
COMMITTEE_METHODS = ("ordinary_bootstrap", "quadratic_eps0.10")
DIVERSITY_LABELS = (40, 100, 200)
GEOMETRY_LABELS = (40, 100, 200)
SCHEDULES = ("epoch4", "epoch40")
HAMMING_MEMBER_CAP = 512

# Realized by TrainingSchedule at the pinned trainer, for the approved call
# pre_project_phase_len=5, post_project_phases=3, joint_epochs_per_phase=5,
# last_only_epochs_per_phase=5, phase_multiplier=1. The trailing two joint
# epochs update the representation after the last projection. They are not
# prototype-embedded, so the checkpoint rule cannot select them.
REALIZED_PHASES = (
    "warm", "warm", "warm", "warm", "warm",
    "joint", "joint", "joint", "joint", "joint",
    "project",
    "last_only", "last_only", "last_only", "last_only", "last_only",
    "joint", "joint", "joint", "joint", "joint",
    "project",
    "last_only", "last_only", "last_only", "last_only", "last_only",
    "joint", "joint", "joint", "joint", "joint",
    "project",
    "last_only", "last_only", "last_only", "last_only", "last_only",
    "joint", "joint",
)

LAYER_EXPECTATION = {
    "warm": {
        "backbone": False,
        "add_on_layers": True,
        "prototype_layer": True,
        "conv_offset": False,
        "head": True,
    },
    "joint": {
        "backbone": True,
        "add_on_layers": True,
        "prototype_layer": True,
        "conv_offset": True,
        "head": False,
    },
    "last_only": {
        "backbone": False,
        "add_on_layers": False,
        "prototype_layer": False,
        "conv_offset": False,
        "head": True,
    },
    "project": {
        "backbone": False,
        "add_on_layers": False,
        "prototype": True,
        "conv_offset": False,
        "head": False,
    },
}

# Joint StepLR multiplies the joint learning rates by 0.1 after every fifth
# joint epoch. Rates below are the rates used during that joint epoch, before
# the step that closes the epoch. Warm and last-only have no scheduler.
JOINT_LR_BEFORE_STEP = (
    (range(1, 6), {"add_on_layers": 0.003, "features": 0.0001, "prototype_tensors": 0.003}),
    (range(6, 11), {"add_on_layers": 3e-4, "features": 1e-5, "prototype_tensors": 3e-4}),
    (range(11, 16), {"add_on_layers": 3e-5, "features": 1e-6, "prototype_tensors": 3e-5}),
    (range(16, 18), {"add_on_layers": 3e-6, "features": 1e-7, "prototype_tensors": 3e-6}),
)
WARM_LR = {"add_on_layers": 0.003, "prototype_tensors": 0.003}
LAST_ONLY_LR = {"class_connection_layer": 1e-4}


def phase_counts() -> dict[str, int]:
    counts = Counter(REALIZED_PHASES)
    return {phase: int(counts[phase]) for phase in ("warm", "joint", "project", "last_only")}


def updates_representation(phase: str) -> bool:
    return phase in {"warm", "joint", "project"}


def updates_head_only(phase: str) -> bool:
    return phase == "last_only"


def schedule_description() -> dict:
    counts = phase_counts()
    if sum(counts.values()) != 40 or tuple(REALIZED_PHASES) != REALIZED_PHASES:
        raise RuntimeError("the 40-epoch phase list is inconsistent")
    if counts != {"warm": 5, "joint": 17, "project": 3, "last_only": 15}:
        raise RuntimeError(f"phase counts drifted: {counts}")
    project_epochs = [index for index, phase in enumerate(REALIZED_PHASES) if phase == "project"]
    joint_ordinal = 0
    learning_rates = []
    for index, phase in enumerate(REALIZED_PHASES):
        if phase == "joint":
            joint_ordinal += 1
            rates = None
            for ordinals, table in JOINT_LR_BEFORE_STEP:
                if joint_ordinal in ordinals:
                    rates = dict(table)
            learning_rates.append(
                {
                    "epoch": index,
                    "phase": phase,
                    "joint_ordinal": joint_ordinal,
                    "learning_rate_used": rates,
                    "scheduler": "StepLR step_size=5 gamma=0.1, stepped at the end of each joint epoch",
                }
            )
        elif phase == "warm":
            learning_rates.append({"epoch": index, "phase": phase, "learning_rate_used": dict(WARM_LR), "scheduler": None})
        elif phase == "last_only":
            learning_rates.append(
                {"epoch": index, "phase": phase, "learning_rate_used": dict(LAST_ONLY_LR), "scheduler": None}
            )
        else:
            learning_rates.append({"epoch": index, "phase": phase, "learning_rate_used": None, "scheduler": None})
    return {
        "name": "40-epoch sensitivity",
        "verify": False,
        "epochs": 40,
        "counts": counts,
        "phases": list(REALIZED_PHASES),
        "project_epochs": project_epochs,
        "projection_events": len(project_epochs),
        "representation_epochs": [index for index, phase in enumerate(REALIZED_PHASES) if updates_representation(phase)],
        "head_only_epochs": [index for index, phase in enumerate(REALIZED_PHASES) if updates_head_only(phase)],
        "trailing_joint_epochs_not_checkpoint_eligible": [38, 39],
        "layers": LAYER_EXPECTATION,
        "learning_rates": learning_rates,
        "checkpoint_rule": (
            "A last-only file outranks a project file. Within a phase, the higher "
            "validation accuracy written into the filename wins. Official-test accuracy "
            "and active-learning outcomes are not inputs."
        ),
        "early_stopping_patience": None,
        "call": {
            "dataset": "vreal_replication",
            "backbone": "squeezenet1_0",
            "verify": False,
            "class_specific": False,
            "num_prototypes_per_class": 16,
            "num_addon_layers": 2,
            "latent_dim_multiplier_exp": 0,
            "pre_project_phase_len": 5,
            "post_project_phases": 3,
            "joint_epochs_per_phase": 5,
            "last_only_epochs_per_phase": 5,
            "phase_multiplier": 1,
            "cluster_coef": -0.8,
            "separation_coef": 0.08,
            "l1_coef": 1e-4,
            "orthogonality_loss": 0.01,
            "lr_multiplier": 1.0,
            "joint_lr_step_size": 5,
            "lr_step_gamma": 0.1,
        },
    }


def sensitivity_model_dir(dataset: str, replicate: int) -> str:
    return f"models/replication_schedule_sensitivity/{dataset}/replicate{int(replicate)}"


def sensitivity_bundle_path(dataset: str, replicate: int) -> str:
    return (
        "results/study_vision_continuous/quadratic_replication/schedule_sensitivity/bundles/"
        f"{dataset}_replicate{int(replicate)}.pt"
    )


def sensitivity_trajectory_dir(dataset: str, replicate: int) -> str:
    return (
        "results/study_vision_continuous/quadratic_replication/schedule_sensitivity/"
        f"{dataset}/replicate{int(replicate)}"
    )


def sensitivity_train_task(task_id: int) -> tuple[str, int]:
    if not 0 <= int(task_id) < len(SENSITIVITY_DATASETS) * len(SENSITIVITY_REPLICATES):
        raise ValueError(f"sensitivity training task {task_id} is outside the six-model grid")
    task_id = int(task_id)
    return SENSITIVITY_DATASETS[task_id // 2], task_id % 2


def sensitivity_al_task(task_id: int) -> tuple[str, int, int]:
    width = len(SENSITIVITY_REPLICATES) * len(SENSITIVITY_AL_SEEDS)
    if not 0 <= int(task_id) < len(SENSITIVITY_DATASETS) * width:
        raise ValueError(f"sensitivity active-learning task {task_id} is outside the twelve-task grid")
    task_id = int(task_id)
    return SENSITIVITY_DATASETS[task_id // width], (task_id % width) // 2, task_id % 2


def median_pairwise_hamming(predicted: np.ndarray, max_members: int = HAMMING_MEMBER_CAP) -> dict:
    """Median fraction of candidates on which two members disagree.

    Committees larger than ``max_members`` contribute evenly spaced members.
    The mean disagreement of the full committee is a separate quantity.
    """
    matrix = np.asarray(predicted)
    if matrix.ndim != 2:
        raise ValueError("predictions must have shape (members, candidates)")
    members = int(matrix.shape[0])
    if members < 2 or matrix.shape[1] < 1:
        raise ValueError("Hamming distance needs at least two members and one candidate")
    if members > max_members:
        index = np.linspace(0, members - 1, max_members).astype(int)
        matrix = matrix[index]
    used = int(matrix.shape[0])
    pieces = []
    block = 32
    for start in range(0, used, block):
        part = matrix[start : start + block]
        later = matrix[start:]
        fraction = np.not_equal(part[:, None, :], later[None, :, :]).mean(axis=-1)
        for row in range(part.shape[0]):
            pieces.append(fraction[row, row + 1 :])
    values = np.concatenate(pieces) if pieces else np.empty(0)
    if values.size == 0:
        raise ValueError("no committee pairs")
    return {
        "median_pairwise_hamming": float(np.median(values)),
        "mean_pairwise_hamming": float(values.mean()),
        "hamming_members": used,
        "hamming_pairs": int(values.size),
        "hamming_is_subsample": used != members,
        "committee_members": members,
    }


def nested_schedule_contrast(rows: list[dict]) -> dict:
    """Average seeds inside a replicate, then average the two replicates.

    Each row has ``replicate``, ``al_seed``, ``gap_epoch40``, and ``gap_epoch4``.
    The gap is an active-learning contrast already computed inside one schedule,
    such as Quadratic-UNREAL accuracy AULC minus random accuracy AULC.
    """
    if not rows:
        raise ValueError("the schedule contrast has no rows")
    seen = set()
    by_replicate: dict[int, list[float]] = {}
    seed_rows = []
    for row in rows:
        replicate = int(row["replicate"])
        al_seed = int(row["al_seed"])
        key = (replicate, al_seed)
        if key in seen:
            raise ValueError(f"duplicate contrast row for replicate {replicate} seed {al_seed}")
        seen.add(key)
        gap40 = float(row["gap_epoch40"])
        gap4 = float(row["gap_epoch4"])
        difference = gap40 - gap4
        by_replicate.setdefault(replicate, []).append(difference)
        seed_rows.append(
            {
                "replicate": replicate,
                "al_seed": al_seed,
                "gap_epoch40": gap40,
                "gap_epoch4": gap4,
                "difference": difference,
            }
        )
    if set(by_replicate) != set(SENSITIVITY_REPLICATES):
        raise ValueError(f"replicates {sorted(by_replicate)} do not match {list(SENSITIVITY_REPLICATES)}")
    replicate_means = []
    for replicate in SENSITIVITY_REPLICATES:
        values = by_replicate[replicate]
        if len(values) != len(SENSITIVITY_AL_SEEDS):
            raise ValueError(f"replicate {replicate} has {len(values)} seeds")
        replicate_means.append(float(np.mean(values)))
    return {
        "rows": seed_rows,
        "replicate_means": {
            int(replicate): float(mean)
            for replicate, mean in zip(SENSITIVITY_REPLICATES, replicate_means)
        },
        "estimate": float(np.mean(replicate_means)),
    }
