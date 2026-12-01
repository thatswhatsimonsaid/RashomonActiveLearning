"""Stage 3 checks. These do not call PySORTD and do not alter Stage 2."""

import pytest

from experiments.study3_regression.stage2.trees import enumerate_fitted, select_optimal
from experiments.study3_regression.stage3.analysis import (
    DesignCache,
    average_design,
    entry_epsilon,
    evaluate_counts,
    variance_parts,
)
from experiments.study3_regression.stage3.designs import EPSILONS, FOUR_POPULATIONS, make_design
from experiments.study3_regression.stage3.enumerate import fitted_geometry, penalized, select_geometry
from experiments.study3_regression.stage3.solver_flags import rashomon_loop_exit


def _cache(name, n, evaluation):
    design = make_design(name)
    design["evaluation"] = tuple(evaluation)
    return DesignCache(design, n, 2)


def test_stage3_enumerator_matches_stage2_on_the_audited_counts():
    counts_list = [(1, 1, 1, 1), (3, 0, 1, 0), (4, 0, 0, 0), (2, 2, 0, 0), (2, 1, 1, 0), (0, 3, 1, 0)]
    for counts in counts_list:
        stage2 = enumerate_fitted(counts, 0.05, 2)
        geometries, sst = fitted_geometry("four", counts, 2, True)
        left = sorted((round(tree.objective, 10), tree.signature) for tree in stage2)
        right = sorted((round(penalized(geometry, 0.05, sst), 10), geometry.signature) for geometry in geometries)
        assert left == right
        winner, _tied = select_optimal(stage2)
        other, _others, _objective = select_geometry(geometries, 0.05, sst)
        assert winner.signature == other.signature


def test_zero_sst_bound_does_not_grow_with_epsilon():
    geometries, sst = fitted_geometry("four", (2, 2, 0, 0), 2, True)
    assert sst == pytest.approx(0.0)
    at_zero, optimal, bound0 = _committee(geometries, sst, 0.0)
    at_one, _optimal, bound1 = _committee(geometries, sst, 1.0)
    assert optimal == pytest.approx(0.0)
    assert bound0 == pytest.approx(0.0)
    assert bound1 == pytest.approx(0.0)
    assert [geometry.signature for geometry in at_zero] == [geometry.signature for geometry in at_one]
    assert len({geometry.signature for geometry in at_zero}) == 1
    assert entry_epsilon(1.0, 0.0) is None


def _committee(geometries, sst, epsilon):
    from experiments.study3_regression.stage3.analysis import _committee as committee

    return committee(geometries, 0.05, sst, epsilon)


def test_designs_are_realizable_at_depth_two():
    for name in ("design_a", "design_b"):
        design = make_design(name)
        counts = tuple(1 for _ in design["response"])
        geometries, sst = fitted_geometry(name, counts, 2, True)
        winner, _tied, objective = select_geometry(geometries, 0.05, sst)
        assert winner.sse == pytest.approx(0.0)
        assert list(winner.prediction) == pytest.approx(design["response"])
        assert objective == pytest.approx(0.05 * sst * winner.n_leaves)


def test_unconditional_gap_is_conditional_gap_times_query_probability():
    cache = _cache("four", 4, FOUR_POPULATIONS["uniform"])
    result = average_design(cache, 0.05, EPSILONS, FOUR_POPULATIONS["uniform"])
    row = result["grid"][0]
    assert row["epsilon"] == 0.0
    assert row["conditional"]["unreal_index"] == pytest.approx(0.3836206896551725)
    assert row["conditional"]["passive"] == pytest.approx(0.24137931034482762)
    for baseline in ("passive", "bootstrap_index"):
        assert row["identity"][baseline]["identity_gap"] == pytest.approx(0.0, abs=1e-9)
    assert row["conditional"]["unreal_index"] > row["conditional"]["bootstrap_index"] > row["conditional"]["passive"]


def test_mass_on_11_unreal_beats_passive_at_depth_two():
    cache = _cache("four", 4, FOUR_POPULATIONS["mass_on_11"])
    row = average_design(cache, 0.05, (0.0,), FOUR_POPULATIONS["mass_on_11"])["grid"][0]
    assert row["conditional"]["unreal_index"] < row["conditional"]["passive"]
    assert row["unconditional"]["unreal_index"] < row["unconditional"]["passive"]
    assert row["identity"]["passive"]["identity_gap"] == pytest.approx(0.0, abs=1e-9)


def test_failure_categories_and_tie_interval():
    cache = _cache("four", 4, FOUR_POPULATIONS["uniform"])
    none = evaluate_counts(cache, (1, 1, 1, 1), 0.05, 0.0)
    one = evaluate_counts(cache, (2, 1, 1, 0), 0.05, 0.0)
    zero = evaluate_counts(cache, (4, 0, 0, 0), 0.05, 0.0)
    tied = evaluate_counts(cache, (0, 3, 1, 0), 0.05, 0.0)
    assert none["category"] == "no_eligible"
    assert one["category"] == "exactly_one"
    assert zero["category"] == "zero_variance"
    assert zero["zero_sst"] is True
    assert tied["category"] == "tied_positive"
    assert tied["tie"]["min_risk"] <= tied["tie"]["uniform_risk"] <= tied["tie"]["max_risk"]
    assert tied["tie"]["index_risk"] == pytest.approx(tied["tie"]["max_risk"])
    assert tied["acquisition"]["unreal_index"] > tied["acquisition"]["bootstrap_index"]


def test_bootstrap_variance_decomposition_and_omission():
    cache = _cache("four", 4, FOUR_POPULATIONS["uniform"])
    outcome = evaluate_counts(cache, (3, 0, 1, 0), 0.05, 0.0)
    assert outcome["omission_probability"] > 0
    checked = 0
    for part in outcome["parts"]:
        assert abs(part["gap"]) < 1e-8
        if part["total"] > 1e-8:
            checked += 1
            assert part["between"] >= -1e-10
            assert part["within"] >= -1e-10
    assert checked >= 1
    laws = outcome["laws"]
    atom = 3
    part = variance_parts(laws["standard"], atom)
    assert part["total"] == pytest.approx(part["between"] + part["within"])


def test_advantage_intervals_do_not_overlap():
    from experiments.study3_regression.stage3.analysis import _advantage_intervals

    rows = _advantage_intervals(1.0, 0.4, 0.5, [(0.5, -0.7)])["any"]
    assert len(rows) == 1
    assert rows[0]["lo"] == pytest.approx(0.5) and rows[0]["hi"] is None
    assert rows[0]["unreal"] == pytest.approx(0.3)
    rows = _advantage_intervals(0.2, 0.4, 0.5, [(0.2, 0.5), (0.8, -0.6)])["any"]
    assert [row["lo"] for row in rows] == [0.0, 0.8]
    assert rows[0]["hi"] == pytest.approx(0.2)
    assert rows[1]["hi"] is None
    rows = _advantage_intervals(0.2, 0.4, 0.5, [(0.3, -0.05), (0.6, -0.05)])["any"]
    assert [(row["lo"], row["hi"]) for row in rows] == [(0.0, 0.3), (0.3, 0.6), (0.6, None)]
    assert rows[0]["hi"] <= rows[1]["lo"]


def test_rashomon_exit_flag_semantics():
    # The next bundle is past the bound, so the scan stops and stays exhausted.
    exhausted, size = rashomon_loop_exit([(0.0, 1), (1.0, 4)], bound=0.5, cap=10, time_inside_limit=[True, True])
    assert exhausted is True and size == 1
    # One bundle jumps over the cap. The size exceeds the cap and is_exhausted is false.
    exhausted, size = rashomon_loop_exit([(0.0, 1), (0.2, 7)], bound=1.0, cap=5, time_inside_limit=[True, True])
    assert exhausted is False and size == 8
    # The clock fails on the second bundle.
    exhausted, size = rashomon_loop_exit([(0.0, 2), (0.2, 2)], bound=1.0, cap=100, time_inside_limit=[True, False])
    assert exhausted is False and size == 4
