"""Checks for the 40-epoch sensitivity specification. These tests do not train."""

import numpy as np
import pytest

from experiments.continuous_unreal.replication_plan import assert_writable, model_dir, trajectory_dir
from experiments.continuous_unreal.schedule_sensitivity import (
    REALIZED_PHASES,
    SENSITIVITY_DATASETS,
    nested_schedule_contrast,
    phase_counts,
    schedule_description,
    sensitivity_al_task,
    sensitivity_bundle_path,
    sensitivity_model_dir,
    sensitivity_train_task,
    sensitivity_trajectory_dir,
    updates_head_only,
    updates_representation,
    median_pairwise_hamming,
)


def test_schedule_counts_and_checkpoint_boundary():
    counts = phase_counts()
    assert counts == {"warm": 5, "joint": 17, "project": 3, "last_only": 15}
    assert len(REALIZED_PHASES) == 40
    assert [index for index, phase in enumerate(REALIZED_PHASES) if phase == "project"] == [10, 21, 32]
    assert REALIZED_PHASES[38:] == ("joint", "joint")
    description = schedule_description()
    assert description["call"]["verify"] is False
    assert description["call"]["num_prototypes_per_class"] == 16
    assert description["early_stopping_patience"] is None
    assert description["trailing_joint_epochs_not_checkpoint_eligible"] == [38, 39]
    head_only = [index for index, phase in enumerate(REALIZED_PHASES) if updates_head_only(phase)]
    representation = [index for index, phase in enumerate(REALIZED_PHASES) if updates_representation(phase)]
    assert len(head_only) == 15
    assert len(representation) == 25
    assert set(head_only).isdisjoint(representation)
    joint_rates = [row for row in description["learning_rates"] if row["phase"] == "joint"]
    assert joint_rates[0]["learning_rate_used"]["features"] == 0.0001
    assert joint_rates[5]["learning_rate_used"]["features"] == 1e-5
    assert joint_rates[16]["learning_rate_used"]["add_on_layers"] == 3e-6


def test_output_paths_stay_out_of_the_locked_trees():
    for dataset in SENSITIVITY_DATASETS:
        for replicate in (0, 1):
            assert sensitivity_model_dir(dataset, replicate) != model_dir(dataset, replicate)
            assert "schedule_sensitivity" in sensitivity_trajectory_dir(dataset, replicate)
            assert sensitivity_trajectory_dir(dataset, replicate) != trajectory_dir(dataset, replicate)
            assert sensitivity_bundle_path(dataset, replicate).endswith(f"{dataset}_replicate{replicate}.pt")
            assert "/bundles/" not in sensitivity_bundle_path(dataset, replicate).replace(
                "schedule_sensitivity/bundles/", ""
            )
    assert_writable(sensitivity_model_dir("kmnist", 0) + "/checkpoint.pth")
    assert_writable(sensitivity_trajectory_dir("cifar10", 1) + "/seed0_masked_random.json")
    with pytest.raises(RuntimeError):
        assert_writable("results/quadratic_pilot/overwrite.json")
    with pytest.raises(RuntimeError):
        assert_writable("results/unrelated/output.json")


def test_task_grids_cover_the_approved_cells_once():
    training = [sensitivity_train_task(task) for task in range(6)]
    assert training == [
        ("kmnist", 0),
        ("kmnist", 1),
        ("cifar10", 0),
        ("cifar10", 1),
        ("imagewoof", 0),
        ("imagewoof", 1),
    ]
    active = [sensitivity_al_task(task) for task in range(12)]
    assert len(set(active)) == 12
    assert active[0] == ("kmnist", 0, 0)
    assert active[1] == ("kmnist", 0, 1)
    assert ("imagewoof", 1, 1) in active


def test_nested_contrast_averages_seeds_before_replicates():
    rows = [
        {"replicate": 0, "al_seed": 0, "gap_epoch40": 0.04, "gap_epoch4": 0.02},
        {"replicate": 0, "al_seed": 1, "gap_epoch40": 0.06, "gap_epoch4": 0.02},
        {"replicate": 1, "al_seed": 0, "gap_epoch40": 0.00, "gap_epoch4": 0.01},
        {"replicate": 1, "al_seed": 1, "gap_epoch40": 0.02, "gap_epoch4": 0.01},
    ]
    aggregated = nested_schedule_contrast(rows)
    assert aggregated["replicate_means"][0] == pytest.approx(0.03)
    assert aggregated["replicate_means"][1] == pytest.approx(0.0)
    assert aggregated["estimate"] == pytest.approx(0.015)


def test_median_hamming_is_the_pairwise_disagreement_fraction():
    predicted = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
        ]
    )
    measured = median_pairwise_hamming(predicted, max_members=512)
    assert measured["hamming_pairs"] == 3
    assert measured["median_pairwise_hamming"] == pytest.approx(0.75)
    assert measured["mean_pairwise_hamming"] == pytest.approx((0.25 + 0.75 + 1.0) / 3)
    assert measured["hamming_is_subsample"] is False
    wide = np.vstack([np.zeros(4, dtype=int), np.ones((600, 4), dtype=int)])
    capped = median_pairwise_hamming(wide, max_members=32)
    assert capped["hamming_members"] == 32
    assert capped["hamming_is_subsample"] is True
