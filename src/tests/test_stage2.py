"""Stage 2 checks that do not need the cluster or PySORTD."""

import random

import pytest

from experiments.study3_regression.stage2.experiment import (
    EPSILONS,
    bootstrap_winner_law,
    compositions,
    evaluate_state,
    multinomial_probability,
    PersistentPermutation,
)
from experiments.study3_regression.stage2.objective import penalized_objective, total_sum_of_squares
from experiments.study3_regression.stage2.trees import (
    enumerate_fitted,
    rashomon_committee,
    select_optimal,
    structure_text,
)


LAM = 0.05
FULL = (1, 1, 1, 1)


def test_penalty_is_lambda_times_sst_times_leaves():
    values = [-2.0, -2.0, 1.0, 3.0]
    sst = total_sum_of_squares([1, 1, 1, 1], values)
    assert sst == pytest.approx(18.0)
    # Constant model.
    objective, sse, _sst, leaves = penalized_objective([[1, 1, 1, 1]], values, LAM)
    assert leaves == 1 and sse == pytest.approx(18.0)
    assert objective == pytest.approx(18.0 + LAM * 18.0)
    # Split on X1: {(-2), (-2)} and {(1), (3)}.
    objective, sse, _sst, leaves = penalized_objective(
        [[1, 1, 0, 0], [0, 0, 1, 1]], values, LAM
    )
    assert leaves == 2 and sse == pytest.approx(2.0)
    assert objective == pytest.approx(2.0 + LAM * 18.0 * 2)


def test_full_sample_optimum_is_the_three_leaf_tree():
    trees = enumerate_fitted(FULL, LAM, max_depth=2)
    optimal, tied = select_optimal(trees)
    assert len(tied) == 1
    assert optimal.n_leaves == 3
    assert optimal.sse == pytest.approx(0.0)
    assert optimal.prediction == pytest.approx((-2.0, -2.0, 1.0, 3.0))
    assert optimal.objective == pytest.approx(LAM * 18.0 * 3)
    assert structure_text(optimal.structure) == "[0 leaf | [1 leaf | leaf]]"


def test_epsilon_zero_is_only_the_optimum_and_committees_nest():
    trees = enumerate_fitted(FULL, LAM, max_depth=2)
    previous = set()
    for epsilon in EPSILONS:
        members, optimal, bound = rashomon_committee(trees, epsilon)
        identities = {tree.structure for tree in members}
        assert optimal.structure in identities
        assert previous <= identities
        assert all(tree.objective <= bound + 1e-7 for tree in members)
        if epsilon == 0:
            assert identities == {optimal.structure}
        previous = identities
    # 4-leaf cost is 3.6 and the optimum is 2.7, so it enters at 1/3.
    wide, _optimal, _bound = rashomon_committee(trees, 0.5)
    narrow, _optimal, _bound = rashomon_committee(trees, 0.2)
    assert any(tree.n_leaves == 4 for tree in wide)
    assert all(tree.n_leaves != 4 for tree in narrow)


def test_depth_one_cannot_represent_the_target():
    trees = enumerate_fitted(FULL, LAM, max_depth=1)
    optimal, _tied = select_optimal(trees)
    assert optimal.n_leaves == 2
    assert optimal.sse == pytest.approx(2.0)
    assert optimal.prediction[2] == pytest.approx(2.0)
    assert optimal.prediction[3] == pytest.approx(2.0)


def test_bootstrap_law_is_a_probability_distribution():
    mass, _tie = bootstrap_winner_law(FULL, LAM, max_depth=2)
    assert sum(mass.values()) == pytest.approx(1.0)
    # Every atom is present, so every bootstrap draw that keeps all four
    # atoms has the same three-leaf winner. Draws that drop an atom can differ.
    assert len(mass) >= 1


def test_multinomial_compositions_sum_to_one():
    probabilities = (0.25, 0.25, 0.25, 0.25)
    total = sum(multinomial_probability(counts, probabilities) for counts in compositions(4, 4))
    assert total == pytest.approx(1.0)


def test_persistent_permutation_does_not_repeat_until_exhausted():
    sampler = PersistentPermutation(random.Random(0))
    seen = [sampler.select([0, 1, 2]) for _ in range(3)]
    assert sorted(seen) == [0, 1, 2]


def test_historical_passive_sample_reseeds_every_call():
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"Y": [0, 1, 2, 3]})
    first = frame.sample(n=1, random_state=7).index[0]
    second = frame.sample(n=1, random_state=7).index[0]
    assert first == second


def test_configured_p_equals_d_is_the_float_one():
    """Study 0 writes max_features=1.0, and the parser keeps the decimal."""
    from src.utils.run_experiment import parse_additional_args

    parsed = parse_additional_args(["max_features=1.0", "max_features_int=1"])
    assert parsed["max_features"] == 1.0
    assert isinstance(parsed["max_features"], float)
    assert parsed["max_features_int"] == 1
    assert isinstance(parsed["max_features_int"], int)
    sklearn = pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor

    forest = RandomForestRegressor(max_features=1.0, n_estimators=1, random_state=0)
    forest.fit([[0, 0], [1, 0], [0, 1], [1, 1]], [-2, -2, 1, 3])
    # sklearn resolves a float fraction on each tree. 1.0 uses every column.
    # Integer 1 would use a single column. Study 0 passes the float.
    assert forest.estimators_[0].max_features_ == 2
    one_column = RandomForestRegressor(max_features=1, n_estimators=1, random_state=0)
    one_column.fit([[0, 0], [1, 0], [0, 1], [1, 1]], [-2, -2, 1, 3])
    assert one_column.estimators_[0].max_features_ == 1


def test_one_step_state_prefers_a_missing_informative_atom():
    # Three copies of (0, 0) and one of (1, 0). Missing atoms are (0, 1) and (1, 1).
    # (0, 1) has the same regression value as (0, 0). (1, 1) is the unseen value 3.
    outcome = evaluate_state((3, 0, 1, 0), LAM, 2, 1.0, (0.25, 0.25, 0.25, 0.25))
    assert outcome is not None
    assert outcome["eligible"] == [1, 3]
    assert outcome["oracle_query"] == 3
    assert outcome["oracle_risk"] <= outcome["query_risk"]["1"]
