"""Stage 5 checks that stay fast. The n=8 map is locked from the saved summary."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.study3_regression.stage3.designs import make_design
from experiments.study3_regression.stage4.exact import Catalog, evaluate, risk_at, select_tree
from experiments.study3_regression.stage5.laws import alpha_risk_steps, audit, population_at
from experiments.study3_regression.stage5.noise import LEAF_MAPS, _fit_batch, _tied_indices


def test_three_laws_match_stage4_on_n4():
    catalog = Catalog(4)
    stage4 = evaluate(catalog, Fraction(1, 20), {"index": tuple(range(8))})
    audited = audit(catalog, Fraction(1, 20))
    risks = audited["risks"]
    assert risks["deterministic"] == stage4["constants"]["bootstrap_index"]
    assert risks["uniform"] == stage4["constants"]["bootstrap_mixture_index"]
    assert risks["passive"] == stage4["constants"]["passive"]
    assert risks["unreal_at_0"] == risk_at(stage4["sweeps"]["unreal_index"], 0)
    assert risks["unreal_at_1"] == risk_at(stage4["sweeps"]["unreal_index"], 1)
    assert audited["tie_probability"] == stage4["bootstrap_draw_tie_probability"]
    # n=4 cannot put mass on all eight atoms, so the two averages agree.
    assert audited["tie_probability_all_datasets"] == audited["tie_probability"]
    assert population_at(audited["records"], 0, audited["risk_scale"]) == risks["deterministic"]
    assert population_at(audited["records"], 1, audited["risk_scale"]) == risks["uniform"]
    # Law 3 is a different committee. It is not the Stage 4 mixture risk.
    assert risks["average"] != risks["uniform"]


def test_alpha_step_function_encloses_exact_risks_on_n4():
    catalog = Catalog(4)
    audited = audit(catalog, Fraction(1, 20))
    steps = alpha_risk_steps(audited["records"], audited["risk_scale"])
    covered = Fraction(0)
    for piece in steps:
        assert piece["hi"] > piece["lo"]
        covered += piece["hi"] - piece["lo"]
    assert covered == 1
    for numerator in range(1, 16):
        alpha = Fraction(numerator, 16)
        direct = population_at(audited["records"], alpha, audited["risk_scale"])
        piece = next(item for item in steps if item["lo"] <= alpha < item["hi"])
        if piece["shell"]:
            assert piece["low"] <= direct <= piece["high"]
        else:
            assert direct == piece["risk"]


def test_noise_fitter_matches_exact_trees_on_small_counts():
    catalog = Catalog(4)
    response = np.asarray(make_design("design_b")["response"], dtype=float)
    keys = [item["key"] for item in LEAF_MAPS]
    for counts in ((1, 1, 1, 1, 0, 0, 0, 0), (2, 0, 1, 0, 1, 0, 0, 0), (0, 0, 0, 0, 1, 1, 1, 1)):
        rows = [atom for atom, count in enumerate(counts) for _ in range(count)]
        atoms = np.asarray(rows, dtype=int)
        objective, prediction, _leaves = _fit_batch(atoms.reshape(1, -1), response[atoms].reshape(1, -1), 0.05)
        winner = _tied_indices(objective[0], keys)[0]
        trees, sst = catalog.by_counts[counts]
        exact, _tied, _objective = select_tree(trees, sst, Fraction(1, 20))
        assert LEAF_MAPS[winner]["text"] == exact.text
        exact_prediction = np.array(exact.prediction, dtype=float) / catalog.denominator
        assert np.max(np.abs(prediction[0, winner] - exact_prediction)) < 1e-8


def test_saved_stage5_summary_locks_the_mixture_identity():
    path = Path(__file__).resolve().parents[2] / "experiments/study3_regression/stage5/output/stage5_summary.json"
    summary = json.loads(path.read_text())
    primary = next(cell for cell in summary["cells"] if cell["lambda"] == "1/20")
    assert primary["risks"]["uniform"] == "73613267/150994944"
    assert primary["risks"]["deterministic"] == "401987131/754974720"
    assert primary["risks"]["passive"] == "84724752871/158544691200"
    assert primary["risks"]["unreal_at_1"] == "171309889/330301440"
    assert primary["risks"]["unreal_at_0"] == "1159871957/1761607680"
    assert primary["tie_probability_eligible_states"] == "10765429171/17138581504"
    assert summary["laws"]["identified_0.487521"] == "law 2"
