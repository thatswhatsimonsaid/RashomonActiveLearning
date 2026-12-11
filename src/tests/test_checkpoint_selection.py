"""The validation-accuracy checkpoint rule. These tests do not load a model."""

import pytest

from experiments.continuous_unreal.checkpoint_selection import (
    INHERITED_CHECKPOINT,
    SAVED_EMBEDDED,
    active_learning_task,
    bundle_task,
    changed_cells,
    checkpoint_bundle_path,
    checkpoint_trajectory_dir,
    file_changes,
    select_max_validation,
    selected_checkpoint,
    unchanged_cells,
    validation_selection_key,
)
from experiments.continuous_unreal.replication_plan import assert_writable, trajectory_dir
from experiments.continuous_unreal.schedule_sensitivity import sensitivity_bundle_path, sensitivity_trajectory_dir


def test_highest_validation_accuracy_outranks_an_earlier_last_only_file():
    names = (
        "11_last_only_0.5340.pth",
        "10_project_0.5200.pth",
        "32_project_0.5640.pth",
        "21_project_0.5760.pth",
    )
    assert select_max_validation(names) == "21_project_0.5760.pth"


def test_a_tie_uses_the_later_epoch_and_ignores_the_phase():
    assert select_max_validation(
        ("33_last_only_1.0000.pth", "37_last_only_1.0000.pth", "34_last_only_1.0000.pth", "32_project_0.9980.pth")
    ) == "37_last_only_1.0000.pth"
    assert validation_selection_key("21_project_0.5000.pth") > validation_selection_key("15_last_only_0.5000.pth")
    assert select_max_validation(("15_last_only_0.5000.pth", "21_project_0.5000.pth")) == "21_project_0.5000.pth"


def test_inventory_selections_match_the_saved_filenames():
    assert selected_checkpoint("kmnist", 0) == "21_project_0.9840.pth"
    assert selected_checkpoint("kmnist", 1) == "37_last_only_1.0000.pth"
    assert selected_checkpoint("cifar10", 0) == "36_last_only_0.8920.pth"
    assert selected_checkpoint("cifar10", 1) == "37_last_only_0.8640.pth"
    assert selected_checkpoint("imagewoof", 0) == "21_project_0.5760.pth"
    assert selected_checkpoint("imagewoof", 1) == "21_project_0.5800.pth"
    assert changed_cells() == (("kmnist", 0), ("imagewoof", 0), ("imagewoof", 1))
    assert unchanged_cells() == (("kmnist", 1), ("cifar10", 0), ("cifar10", 1))
    for key, name in INHERITED_CHECKPOINT.items():
        assert name in SAVED_EMBEDDED[key]
        assert file_changes(*key) is (selected_checkpoint(*key) != name)


def test_reruns_do_not_write_the_existing_trajectories():
    for dataset, replicate in changed_cells():
        new_dir = checkpoint_trajectory_dir(dataset, replicate)
        assert new_dir != sensitivity_trajectory_dir(dataset, replicate)
        assert new_dir != trajectory_dir(dataset, replicate)
        assert checkpoint_bundle_path(dataset, replicate) != sensitivity_bundle_path(dataset, replicate)
        assert checkpoint_bundle_path(dataset, replicate).endswith(f"{dataset}_replicate{replicate}.pt")
        assert_writable(new_dir + "/seed0_masked_random.json")
    assert bundle_task(0) == ("kmnist", 0)
    assert bundle_task(2) == ("imagewoof", 1)
    assert active_learning_task(0) == ("kmnist", 0, 0)
    assert active_learning_task(5) == ("imagewoof", 1, 1)
    with pytest.raises(ValueError):
        bundle_task(3)
    with pytest.raises(ValueError):
        select_max_validation(("3_warm_0.5000.pth",))
