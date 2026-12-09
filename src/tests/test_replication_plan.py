"""Plan checks for the nine-dataset replication. These tests do not read accuracies."""

import numpy as np

from experiments.continuous_unreal.replication_checks import (
    reference_vectorized_counts,
    run_synthetic_checks,
)
from experiments.continuous_unreal.replication_plan import (
    DATASETS,
    combine_datasets,
    checkpoint_sort_key,
    dataset_from_replicates,
    expected_pool_overlap,
    holm,
    primary_contrasts,
    split_seed,
    stream_seed,
    training_seed,
    training_task,
    trajectory_task,
)
from src.utils.quadratic_acquire import vectorized_bootstrap_counts
from src.vision.disjoint_split import split_official_train
from experiments.continuous_unreal.replication_plan import assert_partition


def test_streams_are_separate_and_reproducible():
    for dataset in DATASETS:
        for replicate in range(4):
            values = [
                split_seed(dataset, replicate),
                training_seed(dataset, replicate),
                stream_seed("initial", dataset, replicate, 0),
                stream_seed("acquire", dataset, replicate, 0, "masked", "random"),
                stream_seed("bundle-order", dataset, replicate),
            ]
            assert len(set(values)) == 5
            assert 0 <= training_seed(dataset, replicate) < 2**32
            assert split_seed(dataset, replicate) == split_seed(dataset, replicate)
            assert split_seed(dataset, replicate) != split_seed(dataset, replicate + 1)
        assert split_seed(dataset, 0) != training_seed(dataset, 0)
    assert len({training_seed(dataset, replicate) for dataset in DATASETS for replicate in range(4)}) == 36


def test_task_maps_cover_the_grid_once():
    seen = [training_task(task) for task in range(36)]
    assert len(set(seen)) == 36
    assert seen[0] == ("cifar10", 0)
    assert seen[4] == ("stl10", 0)
    assert seen[35] == ("imagewoof", 3)
    assert trajectory_task(8, 19) == ("imagewoof", 3, 4)
    assert trajectory_task(0, 5) == ("cifar10", 1, 0)


def test_partition_and_distinct_pools():
    labels = np.repeat(np.arange(10), 20)
    parts = []
    for replicate in range(4):
        split = split_official_train(labels, pool_per_class=4, val_per_class=3, seed=split_seed("toy", replicate), num_classes=10)
        # The production partition check requires 100 and 50 per class.
        # Here only the index partition is under test, so call the set logic directly.
        combined = np.concatenate(
            [split["representation_train"], split["representation_validation"], split["acquisition_pool"]]
        )
        assert set(combined.tolist()) == set(range(200))
        parts.append(tuple(split["acquisition_pool"].tolist()))
    assert len(set(parts)) == 4


def test_production_partition_accepts_the_frozen_sizes():
    labels = np.repeat(np.arange(10), 160)
    split = split_official_train(labels, seed=split_seed("wide", 0))
    test = np.arange(80)
    assert_partition(split, 1600, test, 80)


def test_checkpoint_rule_prefers_last_only_then_validation_accuracy():
    assert checkpoint_sort_key("3_last_only_0.40.pth") > checkpoint_sort_key("2_project_0.90.pth")
    assert checkpoint_sort_key("2_project_0.80.pth") > checkpoint_sort_key("2_project_0.70.pth")
    assert checkpoint_sort_key("1_project_0.10.pth") > checkpoint_sort_key("0_warm_0.99.pth")


def test_primary_family_is_the_approved_four():
    assert primary_contrasts() == [
        ("masked", "random"),
        ("dense", "random"),
        ("masked", "ordinary_bootstrap"),
        ("dense", "ordinary_bootstrap"),
    ]


def test_holm_and_satterthwaite_match_their_formulas():
    assert np.allclose(holm([0.01, 0.02, 0.03, 0.04]), [0.04, 0.06, 0.06, 0.06])
    one = dataset_from_replicates([1.0, 3.0])
    other = dataset_from_replicates([1.0, 1.0, 1.0, 1.0])
    combined = combine_datasets([one, other])
    assert combined["datasets"] == 2
    assert abs(combined["mean"] - 1.5) < 1e-12
    assert abs(combined["se"] - 0.5) < 1e-12
    assert abs(combined["df"] - 1.0) < 1e-12
    short = dataset_from_replicates([1.0])
    assert short["included"] is False


def test_expected_pool_overlap_uses_class_sizes():
    assert expected_pool_overlap([5000] * 10) == 20.0
    assert abs(expected_pool_overlap([500] * 10) - 200.0) < 1e-9


def test_bootstrap_draw_has_no_ellipsoid_record():
    import inspect

    from experiments.continuous_unreal.replication_checks import synthetic_quadratic_case
    from experiments.continuous_unreal.run_quadratic_replication import run_arm
    from experiments.continuous_unreal.run_quadratic_trajectories import draw_committee
    from src.utils.quadratic_head import fit_quadratic

    features, labels, identity = synthetic_quadratic_case()
    fit = fit_quadratic(features, labels, identity)
    weights, committee = draw_committee(
        "masked",
        fit,
        features,
        labels,
        None,
        False,
        8,
        np.random.default_rng(0),
    )
    assert committee is None
    assert weights is not None
    assert "if committee is not None" in inspect.getsource(run_arm)


def test_vectorized_bootstrap_matches_the_reference_loop():
    labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3])
    for anchored in (False, True):
        left = vectorized_bootstrap_counts(labels, 8, np.random.default_rng(5), anchored)
        right = reference_vectorized_counts(labels, 8, np.random.default_rng(5), anchored)
        assert np.array_equal(left, right)
    run_synthetic_checks()
