"""Pre-launch checks for the REALPIC runner.

The script compares a from-scratch replay with the locked selected rows, checks
that a saved generator state resumes the same trajectory, and checks that
continuous BREAL stays inside the ellipsoid at both head dimensions. It writes
under ``realpic_expansion/checks`` and does not modify a locked file. Progress
lines do not include accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.realpic_acquire import quad_forms, sample_weights
from experiments.continuous_unreal.realpic_expansion_plan import (
    BREAL_MODE_SQUARED_RADIUS,
    PRIMARY_EPSILON,
    assert_expansion_path,
)
from experiments.continuous_unreal.run_realpic_expansion import load_expansion_bundle, run_trajectory
from experiments.continuous_unreal.run_quadratic_trajectories import fit_head
from src.utils.continuous_samplers import volume_points
from src.utils.quadratic_dense import dense_volume_points
from src.utils.realpic_geometry import breal_alpha

ROOT = Path("/homes/simondn/VREAL")
CHECKS = ROOT / "results/study_vision_continuous/realpic_expansion/checks"


def _selected(history: list[dict]) -> list[dict]:
    return [
        {
            "selected_pool_row": int(row["selected_pool_row"]),
            "ties": int(row["ties"]),
            "selection_margin": float(row["selection_margin"]),
        }
        for row in history
        if "selected_pool_row" in row
    ]


def _consume_uniform(rng: np.random.Generator, kind: str, count: int) -> None:
    if kind == "masked":
        for _ in range(count):
            rng.normal(size=160)
            rng.random()
    else:
        rng.normal(size=(count, 1600))
        rng.random(count)


def check_rng_pattern(identity, pool_features, pool_labels) -> dict:
    from experiments.continuous_unreal.common import nested_label_positions
    from experiments.continuous_unreal.replication_plan import initial_seed

    initial = nested_label_positions(pool_labels, [40], seed=initial_seed("cifar10", 0, 0))[40]
    report = {}
    for kind in ("masked", "dense"):
        fit = fit_head(kind, pool_features[initial], pool_labels[initial], identity)
        left = np.random.default_rng(11)
        right = np.random.default_rng(11)
        if kind == "masked":
            volume_points(fit.weights, fit.stretch(PRIMARY_EPSILON), 8, left)
        else:
            dense_volume_points(fit.weights, fit.hessian_block / (PRIMARY_EPSILON * fit.objective), 8, left)
        _consume_uniform(right, kind, 8)
        report[kind] = left.bit_generator.state["state"]["state"] == right.bit_generator.state["state"]["state"]
        if not report[kind]:
            raise RuntimeError(f"uniform RNG pattern does not match {kind} volume_points")
    return report


def check_breal(identity, pool_features, pool_labels) -> dict:
    from experiments.continuous_unreal.common import nested_label_positions
    from experiments.continuous_unreal.replication_plan import initial_seed

    initial = nested_label_positions(pool_labels, [40], seed=initial_seed("cifar10", 0, 0))[40]
    report = {}
    for kind in ("masked", "dense"):
        fit = fit_head(kind, pool_features[initial], pool_labels[initial], identity)
        dimension = int(fit.weights.numel()) if kind == "masked" else int(fit.dimension)
        alpha = breal_alpha(dimension, BREAL_MODE_SQUARED_RADIUS)
        if alpha != dimension - 1:
            raise RuntimeError(f"BREAL alpha {alpha} is not {dimension - 1}")
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, 256, np.random.default_rng(5), "breal")
        forms = quad_forms(kind, fit, weights, PRIMARY_EPSILON).detach().cpu().numpy()
        gaussian = sample_weights(kind, fit, PRIMARY_EPSILON, 256, np.random.default_rng(6), "gaussian")
        gaussian_forms = quad_forms(kind, fit, gaussian, PRIMARY_EPSILON).detach().cpu().numpy()
        row = {
            "dimension": dimension,
            "alpha": alpha,
            "breal_max_quad": float(forms.max()),
            "breal_mean_quad": float(forms.mean()),
            "expected_mean_quad": dimension / (dimension - 1.0),
            "gaussian_outside_fraction": float(np.mean(gaussian_forms > 2.0)),
        }
        if row["breal_max_quad"] > 2.0 + 1e-4:
            raise RuntimeError(f"BREAL left the ellipsoid on {kind}")
        if abs(row["breal_mean_quad"] - row["expected_mean_quad"]) > 0.15:
            raise RuntimeError(f"BREAL mean quadratic form {row['breal_mean_quad']} is far from {row['expected_mean_quad']}")
        report[kind] = row
        print("BREAL " + json.dumps(row), flush=True)
    return report


def check_prefix(kind: str, method: str, queries: int = 160) -> dict:
    destination = CHECKS / "replay" / f"{kind}_{method}.json"
    payload = run_trajectory(ROOT, "cifar10", 0, 0, kind, method, queries, destination)
    locked_path = (
        ROOT
        / "results/study_vision_continuous/quadratic_replication/cifar10/replicate0"
        / f"seed0_{kind}_{method}.json"
    )
    locked = json.loads(locked_path.read_text())
    left = _selected(payload["history"])
    right = _selected(locked["history"])
    rows_match = [item["selected_pool_row"] for item in left] == [item["selected_pool_row"] for item in right]
    ties_match = [item["ties"] for item in left] == [item["ties"] for item in right]
    margin_gap = max(
        (abs(a["selection_margin"] - b["selection_margin"]) for a, b in zip(left, right)),
        default=0.0,
    )
    matched = rows_match and ties_match and margin_gap <= 1e-8 and len(left) == len(right) == queries
    row = {
        "method": method,
        "head": kind,
        "queries": len(left),
        "rows_match": rows_match,
        "ties_match": ties_match,
        "max_margin_gap": margin_gap,
    }
    print("PREFIX " + json.dumps(row), flush=True)
    if not matched:
        raise RuntimeError(f"replay diverged for {kind} {method}")
    return row


def check_resume(kind: str, method: str) -> dict:
    fresh = CHECKS / "resume" / f"fresh_{kind}_{method}.json"
    continued = CHECKS / "resume" / f"continued_{kind}_{method}.json"
    full = run_trajectory(ROOT, "cifar10", 0, 0, kind, method, 3, fresh)
    partial = CHECKS / "resume" / f"continued_{kind}_{method}.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("".join(json.dumps(row) + "\n" for row in full["history"][:2]))
    if continued.exists():
        continued.unlink()
    resumed = run_trajectory(ROOT, "cifar10", 0, 0, kind, method, 3, continued)
    matched = _selected(full["history"]) == _selected(resumed["history"])
    state_matched = full["history"][-1]["generator_state"] == resumed["history"][-1]["generator_state"]
    row = {"method": method, "head": kind, "selections_match": matched, "final_state_matches": state_matched}
    print("RESUME " + json.dumps(row), flush=True)
    if not matched or not state_matched:
        raise RuntimeError(f"resume diverged for {kind} {method}")
    return row


def main() -> None:
    assert_expansion_path(str(CHECKS / "report.json"))
    CHECKS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_expansion_bundle(ROOT, "cifar10", 0)
    report = {
        "rng_pattern": check_rng_pattern(identity, pool_features, pool_labels),
        "breal": check_breal(identity, pool_features, pool_labels),
        "prefix": [
            check_prefix(kind, method)
            for method in ("random", "ordinary_bootstrap", "anchored_bootstrap", "margin", "leverage", "quadratic_eps0.10")
            for kind in ("masked", "dense")
        ],
        "resume": [
            check_resume("masked", "quadratic_eps0.10"),
            check_resume("masked", "gaussian_qbc"),
            check_resume("masked", "gaussian_head_bald"),
            check_resume("dense", "quadratic_eps0.10"),
            check_resume("dense", "rashomon_bald"),
        ],
        "production_decision": (
            "Generator resume matches a fresh trajectory. Production jobs still recompute "
            "from label 40 so every query has a measured runtime. Locked files are not modified."
        ),
    }
    destination = CHECKS / "launch_checks.json"
    destination.write_text(json.dumps(report))
    print(f"LAUNCH_CHECKS_OK {destination}", flush=True)


if __name__ == "__main__":
    main()
