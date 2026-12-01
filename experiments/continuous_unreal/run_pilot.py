"""Five-seed exploratory pilot. It runs only after sampler validation allows it.

Arms are Random, bootstrap committees of the shared masked objective,
Continuous-UNREAL at four excess tolerances, and Ellipsoid-UNREAL at
epsilon 0.10. A failed ellipsoid rejection does not fall back to hit-and-run,
and a failed hit-and-run chain does not fall back to the ellipsoid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import (
    feature_matrix,
    nested_label_positions,
    score_committee,
    unlabeled_positions,
)
from src.utils.acquisition import bootstrap_committee, class_predictions
from src.utils.continuous_samplers import (
    EllipsoidRejectionError,
    EllipsoidSampler,
    HitAndRunSampler,
)
from src.utils.masked_head import fit_center

EPSILONS = (0.05, 0.10, 0.20, 0.50)


def stream(seed: int, method: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{method}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def accuracy(fit, features, labels) -> float:
    predicted = class_predictions(fit, fit.weights, features).ravel()
    return float(np.mean(predicted == labels))


def one_arm(
    bundle,
    seed: int,
    method: str,
    committee_size: int,
    epsilon: float | None,
    burn: int,
    thin: int,
) -> dict:
    pool = feature_matrix(bundle, bundle["df_pool"])
    test = feature_matrix(bundle, bundle["df_test"])
    pool_labels = bundle["df_pool"]["Y"].to_numpy().astype(int)
    test_labels = bundle["df_test"]["Y"].to_numpy().astype(int)
    identity = bundle["identity"].to(dtype=torch.float64)
    labeled = nested_label_positions(pool_labels, [40], seed=0)[40].tolist()
    rng = stream(seed, method if epsilon is None else f"{method}:{epsilon:.2f}")
    ellipsoid = EllipsoidSampler()
    hit = HitAndRunSampler(burn=burn, thin=thin)
    history = []
    started = time.perf_counter()
    fit = fit_center(pool[labeled], torch.tensor(pool_labels[labeled]), identity)
    history.append(_snapshot(fit, pool_labels, labeled, None, accuracy(fit, test, test_labels), 0.0))
    for step in range(160):
        step_started = time.perf_counter()
        unlabeled = unlabeled_positions(len(pool_labels), np.asarray(labeled, dtype=int))
        record = {"tie_count": 1, "margin": None, "disagreement": None, "rejection_rate": None}
        if method == "random":
            local = int(rng.integers(0, len(unlabeled)))
        elif method == "bootstrap":
            weights = bootstrap_committee(
                pool[labeled], torch.tensor(pool_labels[labeled]), identity, committee_size, rng
            )
            scored = score_committee(fit, weights, pool[unlabeled], tie_rng=rng)
            local = scored["choice"]
            record = {
                "tie_count": scored["ties"],
                "margin": scored["margin"],
                "disagreement": scored["mean_pairwise_disagreement"],
                "rejection_rate": None,
                "negative_weight_fraction": scored["negative_weight_fraction"],
            }
        elif method == "continuous":
            draw = hit.draw(fit, epsilon, committee_size, rng)
            scored = score_committee(fit, draw.weights, pool[unlabeled], tie_rng=rng)
            local = scored["choice"]
            record = _committee_record(scored, draw)
        elif method == "ellipsoid":
            try:
                draw = ellipsoid.draw(fit, epsilon, committee_size, rng)
            except EllipsoidRejectionError as error:
                history.append({"error": str(error), "step": step})
                break
            scored = score_committee(fit, draw.weights, pool[unlabeled], tie_rng=rng)
            local = scored["choice"]
            record = _committee_record(scored, draw)
        else:
            raise ValueError(method)
        labeled.append(int(unlabeled[local]))
        fit = fit_center(pool[labeled], torch.tensor(pool_labels[labeled]), identity)
        history.append(
            _snapshot(
                fit,
                pool_labels,
                labeled,
                int(unlabeled[local]),
                accuracy(fit, test, test_labels),
                time.perf_counter() - step_started,
                **record,
            )
        )
        if step % 20 == 0:
            print(
                f"{method} eps={epsilon} seed={seed} labels={len(labeled)} "
                f"acc={history[-1]['accuracy']:.3f}",
                flush=True,
            )
    return {
        "method": method,
        "epsilon": epsilon,
        "seed": seed,
        "committee_size": committee_size,
        "burn": burn,
        "thin": thin,
        "seconds": time.perf_counter() - started,
        "history": history,
        "final_accuracy": history[-1].get("accuracy"),
        "final_labels": len(labeled),
    }


def _committee_record(scored, draw) -> dict:
    return {
        "tie_count": scored["ties"],
        "margin": scored["margin"],
        "disagreement": scored["mean_pairwise_disagreement"],
        "rejection_rate": draw.rejection_rate,
        "negative_weight_fraction": scored["negative_weight_fraction"],
        "objective_max": float(draw.objective.max()),
        "quad_form_mean": float(draw.quad_form.mean()),
        "fraction_inside_sublevel": float(draw.inside_sublevel.double().mean()),
    }


def _snapshot(fit, pool_labels, labeled, selected, acc, seconds, **extra) -> dict:
    counts = np.bincount(pool_labels[labeled], minlength=10).tolist()
    payload = {
        "labels": len(labeled),
        "selected_pool_row": selected,
        "accuracy": acc,
        "objective": fit.objective,
        "gradient_norm": fit.gradient_norm,
        "seconds": seconds,
        "class_counts": counts,
    }
    payload.update(extra)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    decision = json.loads(Path(args.decision).read_text())
    if not decision.get("continuous_pilot_allowed"):
        print("Continuous-UNREAL pilot was not started.", flush=True)
        print(json.dumps(decision.get("reasons", []), indent=2), flush=True)
        print(
            "Hit-and-run was not replaced by the ellipsoid sampler.",
            flush=True,
        )
        return
    committee_size = int(decision["pilot_committee_size"])
    burn = int(decision.get("pilot_burn", 400))
    thin = int(decision.get("pilot_thin", 10))
    bundle = torch.load(args.bundle, map_location="cpu")
    output_dir = Path(args.output_dir) / bundle["dataset"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for method, epsilon in (
        ("random", None),
        ("bootstrap", None),
        *[("continuous", epsilon) for epsilon in EPSILONS],
        ("ellipsoid", 0.10),
    ):
        suffix = method if epsilon is None else f"{method}_eps{epsilon:.2f}"
        path = output_dir / f"seed{args.seed}_{suffix}.pkl"
        if path.exists():
            print(f"exists {path}", flush=True)
            continue
        result = one_arm(bundle, args.seed, method, committee_size, epsilon, burn, thin)
        with path.open("wb") as handle:
            pickle.dump(result, handle)
        print(f"wrote {path} acc={result['final_accuracy']}", flush=True)


if __name__ == "__main__":
    main()
