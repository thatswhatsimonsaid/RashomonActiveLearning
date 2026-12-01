"""Stage 4 checks. The n=8 population risk is recomputed exactly."""

import json
from fractions import Fraction

from experiments.study3_regression.stage3.enumerate import _catalog, fitted_geometry, penalized, select_geometry
from experiments.study3_regression.stage4.exact import (
    SHAPES,
    Catalog,
    evaluate,
    fit_counts,
    risk_at,
    select_tree,
)


RANKS = {"index": (0, 1, 2, 3, 4, 5, 6, 7)}


def test_depth_two_shapes_match_stage3():
    assert set(SHAPES) == set(_catalog("design_b", 2))
    assert len(SHAPES) == 28


def test_rational_trees_match_stage3_on_shared_counts():
    catalog = Catalog(4)
    for counts in ((1, 1, 1, 1, 0, 0, 0, 0), (2, 0, 1, 0, 1, 0, 0, 0), (4, 0, 0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1, 1, 1)):
        trees, sst = fit_counts(counts, catalog.denominator)
        stage3_trees, stage3_sst = fitted_geometry("design_b", counts, 2, True)
        assert abs(float(sst) - float(stage3_sst)) < 1e-9
        left = sorted((tree.text, tree.leaves) for tree in trees)
        right = sorted(
            (
                _text(tree.structure),
                tree.n_leaves,
            )
            for tree in stage3_trees
        )
        assert left == right
        winner, _tied, optimal = select_tree(trees, sst, Fraction(1, 20))
        other, _others, _stage3_objective = select_geometry(stage3_trees, 0.05, stage3_sst)
        assert winner.leaves == other.n_leaves
        assert abs(float(optimal) - penalized(other, 0.05, stage3_sst)) < 1e-9
        for rational, floated in zip(winner.prediction, other.prediction):
            assert abs(float(Fraction(rational, catalog.denominator)) - float(floated)) < 1e-9


def test_n4_epsilon_one_risks_are_the_stage3_values():
    result = evaluate(Catalog(4), Fraction(1, 20), RANKS)
    assert risk_at(result["sweeps"]["unreal_index"], 1) == Fraction(8835, 4096)
    assert result["constants"]["bootstrap_index"] == Fraction(4103, 2048)
    assert result["constants"]["passive"] == Fraction(77591, 43008)
    assert result["min_objective_gap"] > Fraction(1, 10**8)
    assert result["min_variance_gap"] > Fraction(1, 10**12)
    assert result["min_positive_slack_at_epsilon_one"] > Fraction(1, 10**7)


def test_full_sample_realizes_design_b():
    catalog = Catalog(8)
    counts = (1, 1, 1, 1, 1, 1, 1, 1)
    trees, sst = catalog.by_counts[counts]
    winner, _tied, optimal = select_tree(trees, sst, Fraction(1, 20))
    assert winner.sse == 0
    assert [Fraction(value, catalog.denominator) for value in winner.prediction] == [-3, -3, -1, -1, 1, 4, 1, 4]
    assert optimal == Fraction(1, 20) * sst * winner.leaves


def _text(structure):
    from experiments.study3_regression.stage4.exact import structure_text

    return structure_text(structure)


def test_saved_n8_summary_locks_the_verified_cell():
    """The committed summary is the exact Design B, n=8, lambda=1/20 cell."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    summary = json.loads((root / "experiments/study3_regression/stage4/output/stage4_summary.json").read_text())
    patterns = json.loads((root / "experiments/study3_regression/stage4/output/stage4_patterns.json").read_text())
    unreal = Fraction(summary["headline"]["unreal"])
    bootstrap = Fraction(summary["headline"]["bootstrap"])
    passive = Fraction(summary["headline"]["passive"])
    assert unreal == Fraction(171309889, 330301440)
    assert bootstrap == Fraction(401987131, 754974720)
    assert passive == Fraction(84724752871, 158544691200)
    assert unreal < bootstrap < passive
    assert summary["index_region"]["n_components"] == 5
    assert summary["index_region"]["n_favorable_elementary"] == 995
    assert summary["index_region"]["earliest"] == "131/201"
    assert Fraction(summary["tolerances"]["min_objective_gap"]) == Fraction(1, 480)
    assert Fraction(summary["tolerances"]["min_positive_slack_at_epsilon_one"]) == Fraction(1, 80)
    assert Fraction(summary["tolerances"]["min_variance_gap"]) > Fraction(1, 10**12)
    gap_b = Fraction(summary["decomposition"]["bootstrap"]["positive"]) + Fraction(
        summary["decomposition"]["bootstrap"]["negative"]
    )
    gap_p = Fraction(summary["decomposition"]["passive"]["positive"]) + Fraction(
        summary["decomposition"]["passive"]["negative"]
    )
    assert gap_b == bootstrap - unreal
    assert gap_p == passive - unreal
    assert Fraction(patterns["net_bootstrap"]) == gap_b
    assert Fraction(patterns["net_passive"]) == gap_p
    assert Fraction(patterns["patterns"]["query_differs"]["contribution_bootstrap"]) == gap_b
    assert Fraction(patterns["patterns"]["same_query"]["contribution_bootstrap"]) == 0

