"""Stage 8 datasets.

piecewise and gaussian_noise are the Stage 6 problems, drawn with Stage 8
seeds. hetero and tail_jump are additional and are motivated in the report.
Cuts are quantiles of the initial labeled rows and the pool only.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage6.committee import (
    column_layout,
    fixed_thresholds,
    transform,
)
from experiments.study3_regression.stage6.pilot import N0, QUANTILES, regression_signal

DGPS = (
    {
        "name": "piecewise",
        "family": "stage6",
        "n_features": 2,
        "why": "Stage 6 noiseless depth-2 tree. Comparability.",
    },
    {
        "name": "gaussian_noise",
        "family": "stage6",
        "n_features": 2,
        "why": "Stage 6 Gaussian cell whose terminal separation did not replicate.",
    },
    {
        "name": "hetero",
        "family": "stage8",
        "n_features": 2,
        "why": (
            "The same tree mean with noise scale 0.25 + 0.75|X0|. "
            "A homoskedastic plug-in variance is the wrong noise model."
        ),
    },
    {
        "name": "tail_jump",
        "family": "stage8",
        "n_features": 2,
        "why": (
            "Mean 10 when X0 > 1.5 and 0 otherwise, plus N(0, 0.5^2) noise. "
            "The jump is rare and is not a quartile cut, so a depth-2 tree on "
            "the frozen three-quantile grid cannot isolate it."
        ),
    },
)


def mean_function(name, features):
    features = np.asarray(features, dtype=float)
    if name in ("piecewise", "gaussian_noise", "hetero"):
        return regression_signal(features, 0.0)
    if name == "tail_jump":
        return np.where(features[:, 0] > 1.5, 10.0, 0.0)
    raise ValueError(name)


def noise_scale(name, features):
    """Standard deviation of the response noise at each row. Zero is noiseless."""
    features = np.asarray(features, dtype=float)
    if name == "piecewise":
        return np.zeros(features.shape[0], dtype=float)
    if name == "gaussian_noise":
        return np.full(features.shape[0], 0.5, dtype=float)
    if name == "hetero":
        return 0.25 + 0.75 * np.abs(features[:, 0])
    if name == "tail_jump":
        return np.full(features.shape[0], 0.5, dtype=float)
    raise ValueError(name)


def draw_dataset(name, seed_parts, n_pool, n_test):
    """Rows are labeled, then pool, then test. Test labels exist only for the oracle."""
    spec = next(item for item in DGPS if item["name"] == name)
    rng = np.random.default_rng(np.random.SeedSequence(list(seed_parts)))
    n_rows = N0 + int(n_pool) + int(n_test)
    raw = rng.normal(size=(n_rows, spec["n_features"]))
    mean = mean_function(name, raw)
    scale = noise_scale(name, raw)
    observed = mean + scale * rng.normal(size=n_rows)
    labeled_and_pool = raw[: N0 + n_pool]
    cuts = fixed_thresholds(labeled_and_pool[:N0], labeled_and_pool[N0:], QUANTILES)
    layout = column_layout(labeled_and_pool, cuts)
    binary, names = transform(raw, layout)
    return {
        "name": name,
        "binary": binary,
        "observed": observed,
        "mean": mean,
        "scale": scale,
        "names": names,
        "n_columns": int(binary.shape[1]),
        "n_pool": int(n_pool),
        "n_test": int(n_test),
    }


def split_indices(n_pool, n_test):
    labeled = list(range(N0))
    pool = list(range(N0, N0 + int(n_pool)))
    test = list(range(N0 + int(n_pool), N0 + int(n_pool) + int(n_test)))
    return labeled, pool, test
