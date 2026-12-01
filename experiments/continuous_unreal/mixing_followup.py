"""Longer hit-and-run chains. The objective is nearly constant on the boundary,
so mixing is judged from projections onto the extreme Hessian eigenvectors.
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import feature_matrix, nested_label_positions
from src.utils.continuous_samplers import HitAndRunSampler, gelman_rubin, effective_sample_size
from src.utils.masked_head import fit_center

BURN = 2000
THIN = 20
COUNT = 40
EPSILON = 0.10


def one(bundle_path, label_count, state_index):
    bundle = torch.load(bundle_path, map_location="cpu")
    pool = feature_matrix(bundle, bundle["df_pool"])
    labels = bundle["df_pool"]["Y"].to_numpy()
    identity = bundle["identity"].to(dtype=torch.float64)
    labeled = nested_label_positions(labels, [label_count], seed=0)[label_count]
    fit = fit_center(pool[labeled], torch.tensor(labels[labeled]), identity, max_iter=40)
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    directions = {
        "flattest": eigenvectors[:, 0],
        "sharpest": eigenvectors[:, -1],
        "middle": eigenvectors[:, eigenvectors.shape[1] // 2],
    }
    sampler = HitAndRunSampler(burn=BURN, thin=THIN)
    traces = {"objective": []}
    for name in directions:
        traces[name] = []
    quads = []
    for chain_id in range(4):
        rng = np.random.default_rng(80_000 + 100 * state_index + chain_id)
        start = None
        if chain_id:
            from src.utils.continuous_samplers import whitener

            start = sampler._step(
                fit,
                fit.weights,
                whitener(fit.hessian),
                (1.0 + EPSILON) * fit.objective,
                np.random.default_rng(81_000 + chain_id),
            )
        draw, trace = sampler.chain(fit, EPSILON, COUNT, rng, start=start)
        traces["objective"].append(trace.numpy())
        centered = draw.weights - fit.weights
        for name, direction in directions.items():
            traces[name].append((centered @ direction).numpy())
        quads.append(float(draw.quad_form.mean()))
        print(
            bundle["dataset"],
            label_count,
            "chain",
            chain_id,
            "sec",
            round(draw.seconds, 2),
            "quad",
            round(float(draw.quad_form.mean()), 3),
            "inside",
            float(draw.inside_sublevel.double().mean()),
            flush=True,
        )
    summary = {
        "dataset": bundle["dataset"],
        "label_count": label_count,
        "burn": BURN,
        "thin": THIN,
        "count": COUNT,
        "gradient_norm": fit.gradient_norm,
        "minimum_eigenvalue": float(eigenvalues.min()),
        "condition_number": fit.condition_number,
        "rhat": {name: gelman_rubin(chains) for name, chains in traces.items()},
        "ess": {name: [effective_sample_size(chain) for chain in chains] for name, chains in traces.items()},
        "quad_form_mean": quads,
        "objective_range": [float(np.ptp(chain)) for chain in traces["objective"]],
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


def main():
    rows = []
    specs = [
        ("results/study_vision_continuous/cifar10/bundle.pt", 40, 0),
        ("results/study_vision_continuous/cifar10/bundle.pt", 100, 1),
        ("results/study_vision_continuous/stl10/bundle.pt", 200, 2),
    ]
    for path, count, index in specs:
        rows.append(one(path, count, index))
    output = Path("results/study_vision_continuous/validation/mixing_followup.json")
    output.write_text(json.dumps(rows, indent=2))
    print("wrote", output, flush=True)


if __name__ == "__main__":
    main()
