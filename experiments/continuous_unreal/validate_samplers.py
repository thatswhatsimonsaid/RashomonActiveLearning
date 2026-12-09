"""Compare Ray-UNREAL, Ellipsoid-UNREAL, and Continuous-UNREAL before any trajectory.

The labeled sets are nested uniform subsets of the acquisition pool. They are
not the result of a query policy. Ellipsoid rejection is reported, and it is
not treated as evidence that the ellipsoid covers the Rashomon set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import (
    feature_matrix,
    json_ready,
    nested_label_positions,
    rank_agreement,
    score_committee,
    unlabeled_positions,
)
from src.utils.continuous_samplers import (
    EllipsoidRejectionError,
    EllipsoidSampler,
    HitAndRunSampler,
    RaySampler,
    effective_sample_size,
    gelman_rubin,
)
from src.utils.masked_head import fit_center

LABEL_COUNTS = (40, 100, 200)
COMMITTEE_SIZES = (12, 48, 96, 192)
EPSILONS = (0.05, 0.10, 0.20, 0.50)
PRIMARY_EPSILON = 0.10
SAMPLER_CODE = {"ray": 1, "ellipsoid": 2, "hit-and-run": 3}
GRADIENT_LIMIT = 1e-4
RHAT_LIMIT = 1.15
QUERY_SECOND_LIMIT = 30.0
PILOT_BURN = 400
PILOT_THIN = 10


def fit_state(features, labels, identity):
    started = time.perf_counter()
    fit = fit_center(features, labels, identity, max_iter=80)
    if fit.gradient_norm > GRADIENT_LIMIT:
        fit = fit_center(features, labels, identity, max_iter=200)
    elapsed = time.perf_counter() - started
    return fit, {
        "objective": fit.objective,
        "gradient_norm": fit.gradient_norm,
        "newton_decrement": fit.newton_decrement,
        "line_search_decrease": fit.line_search_decrease,
        "minimum_eigenvalue": fit.minimum_eigenvalue,
        "maximum_eigenvalue": fit.maximum_eigenvalue,
        "condition_number": fit.condition_number,
        "seconds": elapsed,
        "curvature_note": fit.curvature_note(),
    }


def _draw_record(draw, fit, features) -> dict:
    scored = score_committee(fit, draw.weights, features)
    record = {
        "sampler": draw.sampler,
        "epsilon": draw.epsilon,
        "count": int(draw.weights.shape[0]),
        "attempts": draw.attempts,
        "seconds": draw.seconds,
        "rejection_rate": draw.rejection_rate,
        "objective_min": float(draw.objective.min()),
        "objective_mean": float(draw.objective.mean()),
        "objective_max": float(draw.objective.max()),
        "quad_form_mean": float(draw.quad_form.mean()),
        "quad_form_max": float(draw.quad_form.max()),
        "fraction_inside_ellipsoid": float(draw.inside_ellipsoid.double().mean()),
        "fraction_inside_sublevel": float(draw.inside_sublevel.double().mean()),
        "negative_weight_fraction": scored["negative_weight_fraction"],
        "mean_entropy": scored["mean_entropy"],
        "unanimous_fraction": scored["unanimous_fraction"],
        "mean_pairwise_disagreement": scored["mean_pairwise_disagreement"],
        "selection_margin": scored["margin"],
        "selection_ties": scored["ties"],
        "selected_votes": scored["selected_votes"],
    }
    return record, scored["scores"]


def mixing_study(fit, epsilon: float, state_index: int) -> dict:
    sampler = HitAndRunSampler(burn=PILOT_BURN, thin=PILOT_THIN)
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    flat = eigenvectors[:, 0]
    sharp = eigenvectors[:, -1]
    traces = []
    flat_traces = []
    sharp_traces = []
    draws = []
    for chain_id in range(4):
        rng = np.random.default_rng(50_000 + 1000 * state_index + chain_id)
        start = None
        if chain_id:
            start = sampler._step(
                fit,
                fit.weights,
                sampler_direction_scale(fit),
                (1.0 + epsilon) * fit.objective,
                np.random.default_rng(90_000 + chain_id),
            )
        draw, trace = sampler.chain(fit, epsilon, count=48, rng=rng, start=start)
        draws.append(draw)
        traces.append(trace.numpy())
        centered = draw.weights - fit.weights
        flat_traces.append((centered @ flat).numpy())
        sharp_traces.append((centered @ sharp).numpy())
        print(
            f"  chain {chain_id} seconds={draw.seconds:.1f} "
            f"inside={float(draw.inside_sublevel.double().mean()):.3f} "
            f"quad_mean={float(draw.quad_form.mean()):.2f}",
            flush=True,
        )
    return {
        "burn": sampler.burn,
        "thin": sampler.thin,
        "retained": 48,
        "rhat_objective": gelman_rubin(traces),
        "rhat_flattest": gelman_rubin(flat_traces),
        "rhat_sharpest": gelman_rubin(sharp_traces),
        "ess_objective": [effective_sample_size(trace) for trace in traces],
        "minimum_eigenvalue": float(eigenvalues.min()),
        "seconds": [draw.seconds for draw in draws],
        "fraction_inside_sublevel": [float(draw.inside_sublevel.double().mean()) for draw in draws],
        "fraction_inside_ellipsoid": [float(draw.inside_ellipsoid.double().mean()) for draw in draws],
        "quad_form_mean": [float(draw.quad_form.mean()) for draw in draws],
        "objective_max_ratio": [float(draw.objective.max() / fit.objective) for draw in draws],
    }


def sampler_direction_scale(fit):
    from src.utils.continuous_samplers import whitener

    return whitener(fit.hessian)


def compare_sizes(fit, features, state_index: int) -> dict:
    ray = RaySampler()
    ellipsoid = EllipsoidSampler()
    hit = HitAndRunSampler(burn=PILOT_BURN, thin=PILOT_THIN)
    report = {}
    for size in COMMITTEE_SIZES:
        entry = {"size": size}
        stored = {}
        for name, sampler in (("ray", ray), ("ellipsoid", ellipsoid), ("hit-and-run", hit)):
            replicates = []
            for replicate in range(2):
                rng = np.random.default_rng(
                    1000 * state_index + 100 * size + 10 * replicate + SAMPLER_CODE[name]
                )
                try:
                    draw = sampler.draw(fit, PRIMARY_EPSILON, size, rng)
                except EllipsoidRejectionError as error:
                    entry[name] = {"error": str(error)}
                    break
                record, scores = _draw_record(draw, fit, features)
                replicates.append((record, scores))
                print(
                    f"  {name} size={size} replicate={replicate} seconds={draw.seconds:.1f} "
                    f"rejection={draw.rejection_rate:.3f}",
                    flush=True,
                )
            if name not in entry and len(replicates) == 2:
                entry[name] = {
                    "first": replicates[0][0],
                    "second": replicates[1][0],
                    "replicate_agreement": rank_agreement(replicates[0][1], replicates[1][1]),
                }
                stored[name] = replicates[0][1]
        if "ray" in stored and "ellipsoid" in stored:
            entry["ray_vs_ellipsoid"] = rank_agreement(stored["ray"], stored["ellipsoid"])
        if "ellipsoid" in stored and "hit-and-run" in stored:
            entry["ellipsoid_vs_hit_and_run"] = rank_agreement(stored["ellipsoid"], stored["hit-and-run"])
        if "ray" in stored and "hit-and-run" in stored:
            entry["ray_vs_hit_and_run"] = rank_agreement(stored["ray"], stored["hit-and-run"])
        report[str(size)] = entry
    return report


def epsilon_sweep(fit, features, state_index: int) -> dict:
    samplers = {
        "ray": RaySampler(),
        "ellipsoid": EllipsoidSampler(),
        "hit-and-run": HitAndRunSampler(burn=PILOT_BURN, thin=PILOT_THIN),
    }
    report = {}
    for epsilon in EPSILONS:
        entry = {}
        for name, sampler in samplers.items():
            rng = np.random.default_rng(
                7000 * state_index + int(epsilon * 1000) + SAMPLER_CODE[name]
            )
            try:
                draw = sampler.draw(fit, epsilon, 48, rng)
            except EllipsoidRejectionError as error:
                entry[name] = {"error": str(error)}
                continue
            record, _scores = _draw_record(draw, fit, features)
            entry[name] = record
        report[f"{epsilon:.2f}"] = entry
    return report


def decide(payload: dict) -> dict:
    reasons = []
    gradients = [state["fit"]["gradient_norm"] for state in payload["states"]]
    decreases = [
        state["fit"]["line_search_decrease"] / max(state["fit"]["objective"], 1e-12)
        for state in payload["states"]
    ]
    if max(gradients) > GRADIENT_LIMIT:
        reasons.append(
            f"largest gradient norm is {max(gradients):.3e}, above {GRADIENT_LIMIT:.0e}"
        )
    if max(decreases) > 1e-4:
        reasons.append(
            "a feasible line-search decrease exceeds 1e-4 of the optimized value, "
            "so the recorded center is not accurate enough for the sublevel set"
        )
    objective_rhats = [state["mixing"]["rhat_objective"] for state in payload["states"]]
    projection_rhats = [
        value
        for state in payload["states"]
        for value in (state["mixing"].get("rhat_flattest"), state["mixing"].get("rhat_sharpest"))
        if value is not None
    ]
    nonfinite_projection = [
        value for value in projection_rhats if value is None or not np.isfinite(value)
    ]
    finite_projection = [value for value in projection_rhats if value is not None and np.isfinite(value)]
    if nonfinite_projection:
        reasons.append(
            "an eigenvector-projection R-hat is uninformative. A constant trace is not treated as R-hat 1, "
            "and it does not pass the mixing gate."
        )
    elif finite_projection and max(finite_projection) > RHAT_LIMIT:
        reasons.append(
            f"largest eigenvector-projection R-hat is {max(finite_projection):.3f}, above {RHAT_LIMIT}. "
            "The objective R-hat is not used for this gate: in this dimension the chain sits on the "
            "level surface, so the objective is nearly constant even when the chains disagree. "
            "Continuous-UNREAL is not replaced by the ellipsoid sampler."
        )
    elif any(value is None or not np.isfinite(value) for value in objective_rhats):
        reasons.append(
            "the objective R-hat is uninformative. A constant trace is not treated as R-hat 1."
        )
    elif max(objective_rhats) > RHAT_LIMIT:
        reasons.append(
            f"largest objective R-hat is {max(objective_rhats):.3f}, above {RHAT_LIMIT}. "
            "Continuous-UNREAL is not replaced by the ellipsoid sampler."
        )
    outside = [
        fraction
        for state in payload["states"]
        for fraction in state["mixing"]["fraction_inside_sublevel"]
        if fraction < 1.0
    ]
    if outside:
        reasons.append("a hit-and-run sample fell outside the exact sublevel set")
    affordable = []
    for size in COMMITTEE_SIZES:
        seconds = []
        for state in payload["states"]:
            block = state["committees"][str(size)].get("hit-and-run", {})
            first = block.get("first")
            if first:
                seconds.append(first["seconds"])
        if seconds and max(seconds) <= QUERY_SECOND_LIMIT:
            affordable.append(size)
    if not reasons and not affordable:
        reasons.append(
            f"no hit-and-run committee in {list(COMMITTEE_SIZES)} finished within "
            f"{QUERY_SECOND_LIMIT:.0f}s. Continuous-UNREAL is not replaced by an approximate sampler."
        )
    return {
        "continuous_pilot_allowed": not reasons,
        "pilot_committee_size": max(affordable) if not reasons else None,
        "reasons": reasons,
        "gradient_limit": GRADIENT_LIMIT,
        "rhat_limit": RHAT_LIMIT,
        "query_second_limit": QUERY_SECOND_LIMIT,
        "pilot_burn": PILOT_BURN,
        "pilot_thin": PILOT_THIN,
        "note": (
            "Ellipsoid-UNREAL is uniform on the ellipsoid intersected with the exact "
            "sublevel set. A low rejection rate does not show that this intersection "
            "covers the sublevel set. Rank agreement is the acquisition comparison."
        ),
    }


def run_dataset(bundle_path: Path, output_dir: Path) -> None:
    bundle = torch.load(bundle_path, map_location="cpu")
    pool = feature_matrix(bundle, bundle["df_pool"])
    labels = bundle["df_pool"]["Y"].to_numpy()
    identity = bundle["identity"].to(dtype=torch.float64)
    positions = nested_label_positions(labels, list(LABEL_COUNTS), seed=0)
    states = []
    for state_index, count in enumerate(LABEL_COUNTS):
        labeled = positions[count]
        print(f"{bundle['dataset']} labels={count}", flush=True)
        fit, fit_record = fit_state(pool[labeled], torch.tensor(labels[labeled], dtype=torch.long), identity)
        print(
            f"  fit objective={fit.objective:.6f} grad={fit.gradient_norm:.3e} "
            f"lambda_min={fit.minimum_eigenvalue:.3e} kappa={fit.condition_number:.3e} "
            f"seconds={fit_record['seconds']:.1f}",
            flush=True,
        )
        unlabeled = unlabeled_positions(len(labels), labeled)
        try:
            mixing = mixing_study(fit, PRIMARY_EPSILON, state_index)
            committees = compare_sizes(fit, pool[unlabeled], state_index)
            sweep = epsilon_sweep(fit, pool[unlabeled], state_index)
        except ValueError as error:
            print(f"  sampler failure: {error}", flush=True)
            mixing = {
                "error": str(error),
                "rhat_objective": 99.0,
                "fraction_inside_sublevel": [0.0],
            }
            committees = {str(size): {} for size in COMMITTEE_SIZES}
            sweep = {}
        states.append(
            {
                "label_count": count,
                "fit": fit_record,
                "mixing": mixing,
                "committees": committees,
                "epsilon_sweep": sweep,
            }
        )
    payload = {
        "dataset": bundle["dataset"],
        "checkpoint": bundle["checkpoint"],
        "budget": bundle["budget"],
        "primary_epsilon": PRIMARY_EPSILON,
        "states": states,
        "distributions": {
            "ray": "uniform radius fraction along Uniform[-1/2, 1/2] directions of the corrected ellipsoid; no objective rejection",
            "ellipsoid": "uniform in the ellipsoid, then rejected unless the true objective is at most (1+epsilon) times the optimized value",
            "hit-and-run": "preconditioned hit-and-run on the exact sublevel set; ellipsoid membership is diagnostic only",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{bundle['dataset']}_report.json"
    report_path.write_text(json.dumps(json_ready(payload)))
    print(f"wrote {report_path}", flush=True)


def combine(output_dir: Path) -> None:
    reports = []
    for name in ("cifar10", "stl10"):
        path = output_dir / f"{name}_report.json"
        reports.append(json.loads(path.read_text()))
    payload = {"datasets": reports}
    payload["states"] = [state for report in reports for state in report["states"]]
    decision = decide(payload)
    decision["datasets"] = [report["dataset"] for report in reports]
    decision["budgets"] = {report["dataset"]: report["budget"] for report in reports}
    (output_dir / "decision.json").write_text(json.dumps(json_ready(decision), indent=2))
    print(json.dumps(json_ready(decision), indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    for bundle in args.bundle:
        run_dataset(Path(bundle), output_dir)
    combine(output_dir)


if __name__ == "__main__":
    main()
