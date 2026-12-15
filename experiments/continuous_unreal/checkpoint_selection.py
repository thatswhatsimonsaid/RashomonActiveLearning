"""Validation-accuracy checkpoint rule for the saved 40-epoch ProtoPNets.

Active learning reads prototype similarities. The inherited rule prefers a
last-only file over a projection even when the projection's filename
validation accuracy is higher. This module selects the saved embedded
checkpoint with the highest filename validation accuracy. A later epoch breaks
a tie. The phase name does not. Official-test accuracy and active-learning
outcomes are not inputs.

The filename inventory is the set of embedded checkpoints saved by the
40-epoch runs. Last-only files that follow one projection can share the
backbone, add-on, and prototype tensors, and then the similarities do not
change. Whether they do is measured from the tensors, not assumed here.
"""

from __future__ import annotations

SENSITIVITY_DATASETS = ("kmnist", "cifar10", "imagewoof")
REPLICATES = (0, 1)
AL_SEEDS = (0, 1)
HEADS = ("masked", "dense")
METHODS = (
    "random",
    "ordinary_bootstrap",
    "margin",
    "quadratic_eps0.10",
)
BASELINES = ("random", "ordinary_bootstrap", "margin")
SCHEDULE_TAG = "max_validation"
INHERITED_TAG = "epoch40"
HEAD_PARAMETER = "prototype_prediction_head.class_connection_layer.weight"

SELECTION_RULE = (
    "Among saved embedded checkpoints, whose filenames contain project or "
    "last_only, choose the highest validation accuracy written in the filename. "
    "If those accuracies tie, choose the later epoch, then the filename. "
    "The phase does not break a tie. Official-test accuracy and active-learning "
    "outcomes are not inputs."
)

# Filenames present after the 40-epoch runs. The runner checks the directory
# against this inventory before it scores or featurizes anything.
SAVED_EMBEDDED = {
    ("kmnist", 0): (
        "10_project_0.9800.pth",
        "11_last_only_0.9800.pth",
        "12_last_only_0.9800.pth",
        "13_last_only_0.9800.pth",
        "14_last_only_0.9800.pth",
        "15_last_only_0.9800.pth",
        "21_project_0.9840.pth",
        "32_project_0.9820.pth",
    ),
    ("kmnist", 1): (
        "10_project_0.9880.pth",
        "21_project_0.9900.pth",
        "22_last_only_0.9940.pth",
        "23_last_only_0.9940.pth",
        "24_last_only_0.9940.pth",
        "25_last_only_0.9940.pth",
        "26_last_only_0.9940.pth",
        "32_project_0.9980.pth",
        "33_last_only_1.0000.pth",
        "34_last_only_1.0000.pth",
        "36_last_only_1.0000.pth",
        "37_last_only_1.0000.pth",
    ),
    ("cifar10", 0): (
        "10_project_0.8360.pth",
        "11_last_only_0.8560.pth",
        "12_last_only_0.8560.pth",
        "13_last_only_0.8560.pth",
        "14_last_only_0.8600.pth",
        "21_project_0.8680.pth",
        "22_last_only_0.8820.pth",
        "24_last_only_0.8820.pth",
        "26_last_only_0.8840.pth",
        "32_project_0.8820.pth",
        "33_last_only_0.8880.pth",
        "34_last_only_0.8880.pth",
        "36_last_only_0.8920.pth",
    ),
    ("cifar10", 1): (
        "10_project_0.8200.pth",
        "11_last_only_0.8380.pth",
        "13_last_only_0.8420.pth",
        "21_project_0.8400.pth",
        "22_last_only_0.8540.pth",
        "24_last_only_0.8540.pth",
        "25_last_only_0.8540.pth",
        "26_last_only_0.8560.pth",
        "32_project_0.8580.pth",
        "33_last_only_0.8580.pth",
        "35_last_only_0.8580.pth",
        "36_last_only_0.8600.pth",
        "37_last_only_0.8640.pth",
    ),
    ("imagewoof", 0): (
        "10_project_0.5200.pth",
        "11_last_only_0.5340.pth",
        "21_project_0.5760.pth",
        "32_project_0.5640.pth",
    ),
    ("imagewoof", 1): (
        "10_project_0.5300.pth",
        "11_last_only_0.5460.pth",
        "21_project_0.5800.pth",
        "32_project_0.5740.pth",
    ),
}

# Checkpoints used for the bundles in the 40-epoch comparison.
INHERITED_CHECKPOINT = {
    ("kmnist", 0): "12_last_only_0.9800.pth",
    ("kmnist", 1): "37_last_only_1.0000.pth",
    ("cifar10", 0): "36_last_only_0.8920.pth",
    ("cifar10", 1): "37_last_only_0.8640.pth",
    ("imagewoof", 0): "11_last_only_0.5340.pth",
    ("imagewoof", 1): "11_last_only_0.5460.pth",
}


def parse_checkpoint_name(name: str) -> dict:
    if not name.endswith(".pth") or name.count("_") < 2:
        raise ValueError(f"unrecognized checkpoint name {name}")
    epoch_text, remainder = name.split("_", 1)
    if not epoch_text.isdigit():
        raise ValueError(f"checkpoint epoch is not an integer: {name}")
    if "_project_" in name:
        phase = "project"
    elif "_last_only_" in name:
        phase = "last_only"
    else:
        phase = "other"
    accuracy = float(name.rsplit("_", 1)[-1].replace(".pth", ""))
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError(f"filename accuracy is outside [0, 1]: {name}")
    return {"name": name, "epoch": int(epoch_text), "phase": phase, "accuracy": accuracy}


def is_embedded(name: str) -> bool:
    return parse_checkpoint_name(name)["phase"] in {"project", "last_only"}


def validation_selection_key(name: str) -> tuple:
    parsed = parse_checkpoint_name(name)
    if parsed["phase"] not in {"project", "last_only"}:
        raise ValueError(f"{name} is not an embedded checkpoint")
    return (parsed["accuracy"], parsed["epoch"], name)


def select_max_validation(names: list[str] | tuple[str, ...]) -> str:
    embedded = [name for name in names if is_embedded(name)]
    if not embedded:
        raise ValueError("no embedded checkpoint to select")
    return max(embedded, key=validation_selection_key)


def selected_checkpoint(dataset: str, replicate: int) -> str:
    key = (dataset, int(replicate))
    if key not in SAVED_EMBEDDED:
        raise KeyError(f"{dataset} replicate {replicate} is outside the six-run inventory")
    return select_max_validation(SAVED_EMBEDDED[key])


def file_changes(dataset: str, replicate: int) -> bool:
    key = (dataset, int(replicate))
    return selected_checkpoint(dataset, replicate) != INHERITED_CHECKPOINT[key]


def changed_cells() -> tuple[tuple[str, int], ...]:
    return tuple(
        (dataset, replicate)
        for dataset in SENSITIVITY_DATASETS
        for replicate in REPLICATES
        if file_changes(dataset, replicate)
    )


def unchanged_cells() -> tuple[tuple[str, int], ...]:
    return tuple(
        (dataset, replicate)
        for dataset in SENSITIVITY_DATASETS
        for replicate in REPLICATES
        if not file_changes(dataset, replicate)
    )


def checkpoint_output_root() -> str:
    return (
        "results/study_vision_continuous/quadratic_replication/"
        "schedule_sensitivity/checkpoint_selection"
    )


def checkpoint_bundle_path(dataset: str, replicate: int) -> str:
    return f"{checkpoint_output_root()}/bundles/{dataset}_replicate{int(replicate)}.pt"


def checkpoint_trajectory_dir(dataset: str, replicate: int) -> str:
    return f"{checkpoint_output_root()}/{dataset}/replicate{int(replicate)}"


def bundle_task(task_id: int) -> tuple[str, int]:
    cells = changed_cells()
    if not 0 <= int(task_id) < len(cells):
        raise ValueError(f"checkpoint bundle task {task_id} is outside the cells whose file changes")
    return cells[int(task_id)]


def active_learning_task(task_id: int) -> tuple[str, int, int]:
    cells = changed_cells()
    width = len(AL_SEEDS)
    if not 0 <= int(task_id) < len(cells) * width:
        raise ValueError(f"checkpoint active-learning task {task_id} is outside the changed grid")
    task_id = int(task_id)
    dataset, replicate = cells[task_id // width]
    return dataset, replicate, task_id % width
