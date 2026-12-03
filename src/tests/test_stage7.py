"""Stage 7 design checks. The simulations themselves are not run here."""

import numpy as np

from experiments.study3_regression.stage6.pilot import DGPS, DEPTH, N0, POOL, BUDGET, LAMBDA
from experiments.study3_regression.stage7.protocol import (
    GAUSSIAN,
    MIN_ROWS,
    SEED_CONFIRM,
    depth3_mean,
    select_by_shape,
)


def test_confirmation_uses_the_stage6_gaussian_cell():
    assert GAUSSIAN is DGPS[2]
    assert GAUSSIAN["phi"] == 0.5
    assert GAUSSIAN["n_features"] == 2
    assert GAUSSIAN["alpha"] == 0.0
    assert DEPTH == 2
    assert (N0, POOL, BUDGET, LAMBDA) == (20, 100, 20, 0.01)


def test_confirmation_seed_stream_is_not_the_stage6_stream():
    stage6 = np.random.SeedSequence([1542, 2, 0, 0]).generate_state(8)
    confirmation = np.random.SeedSequence([SEED_CONFIRM, 0, 0, 0]).generate_state(8)
    assert SEED_CONFIRM != 1542
    assert not np.array_equal(stage6, confirmation)


def test_depth3_mean_has_eight_levels_and_needs_every_signal_feature():
    signs = np.array([[x0, x1, x2] for x0 in (-1.0, 1.0) for x1 in (-1.0, 1.0) for x2 in (-1.0, 1.0)])
    values = depth3_mean(np.column_stack([signs, np.zeros((8, 2))]))
    assert set(values.tolist()) == set(range(8))
    for coordinate in range(3):
        flipped = signs.copy()
        flipped[:, coordinate] *= -1.0
        assert not np.array_equal(depth3_mean(flipped), values)


def test_dataset_rule_uses_shape_and_keeps_one_copy_of_a_shared_design():
    rows = [
        {"name": "servo", "n": 167, "p": 4, "xhash": "servo"},
        {"name": "optical", "n": 5000, "p": 64, "xhash": "optical"},
        {"name": "cps", "n": 534, "p": 20, "xhash": "cps"},
        {"name": "yacht", "n": 308, "p": 6, "xhash": "yacht"},
        {"name": "concrete-slump", "n": 103, "p": 7, "xhash": "slump"},
        {"name": "concrete-flow", "n": 103, "p": 7, "xhash": "slump"},
        {"name": "concrete-cs", "n": 103, "p": 7, "xhash": "slump"},
        {"name": "airquality", "n": 90, "p": 3, "xhash": "air"},
        {"name": "sync", "n": 40, "p": 2, "xhash": "sync"},
        {"name": "Synthetic_Regression_Baseline", "n": 100, "p": 2, "xhash": "synth"},
    ]
    chosen = [row["name"] for row in select_by_shape(rows)]
    assert chosen == ["airquality", "concrete-cs", "servo", "yacht"]
    assert all(row["n"] >= MIN_ROWS and row["p"] <= 12 for row in select_by_shape(rows))
    assert "concrete-flow" not in chosen and "concrete-slump" not in chosen
    assert "cps" not in chosen
    assert "sync" not in chosen
    assert "Synthetic_Regression_Baseline" not in chosen
