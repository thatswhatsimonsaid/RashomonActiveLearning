"""Chord truncation, known-distribution checks, and three uniform samplers.

The output directory is new. This script does not write the validation
decision and does not start an active-learning trajectory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments.continuous_unreal.common import (
    feature_matrix,
    json_ready,
    nested_label_positions,
    unlabeled_positions,
)
from src.utils.acquisition import class_predictions, vote_entropy
from src.utils.continuous_samplers import (
    HitAndRunSampler,
    _unit,
    audit_chord,
    ball_bracket_ellipsoid_end,
    ball_coordinate_autocorrelation,
    corrected_chord,
    covariance_ball_chain,
    ellipsoid_chord_limits,
    ess_diagnostic,
    hit_and_run_ball,
    hit_and_run_ellipsoid,
    hybrid_ball_chain,
    mean_coordinate_autocorrelation,
    sample_uniform_ball,
    split_rank_rhat,
    whitener,
)
from src.utils.masked_head import fit_center, logits

LABEL_COUNTS = (40, 100, 200)
EPSILONS = (0.05, 0.10, 0.20, 0.50)
PRIMARY_EPSILON = 0.10
BURN = 250
THIN = 10
COUNT = 30
ADAPT_STEPS = 300
CHAINS = 4
CENTER_DIRECTIONS = 80
BOUNDARY_DIRECTIONS = 20
PREDICT_ROWS = 200
TOP_SET = 20


def _quantiles(values: list[float] | np.ndarray) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {}
    percentiles = np.percentile(array, [0, 10, 50, 90, 100])
    return {
        "min": float(percentiles[0]),
        "p10": float(percentiles[1]),
        "median": float(percentiles[2]),
        "p90": float(percentiles[3]),
        "max": float(percentiles[4]),
    }


def _diagnostic_block(chains: list[np.ndarray]) -> dict:
    ranked = split_rank_rhat(chains)
    ess = [ess_diagnostic(chain) for chain in chains]
    return {
        "split_rhat": ranked,
        "ess": [
            {"status": item["status"], "reason": item["reason"], "ess": item["ess"], "n": item["n"]}
            for item in ess
        ],
    }


def geometry_report() -> dict:
    """Balls and ellipsoids in dimensions 2, 10, and 160."""
    rng = np.random.default_rng(0)
    balls = []
    ellipsoids = []
    brackets = []
    for dimension in (2, 10, 160):
        steps = 20000
        draws = hit_and_run_ball(dimension, steps, rng)
        volume = sample_uniform_ball(dimension, steps, rng)
        lags = {}
        for lag in (1, 5, 20):
            measured = mean_coordinate_autocorrelation(draws, lag)
            expected = ball_coordinate_autocorrelation(dimension, lag)
            lags[str(lag)] = {"measured": measured, "exact": expected, "error": measured - expected}
        coordinate = draws[:, 0]
        ess = ess_diagnostic(coordinate)
        rho = ball_coordinate_autocorrelation(dimension, 1)
        ar1_ess = steps * (1.0 - rho) / (1.0 + rho)
        radii = np.linalg.norm(draws, axis=1)
        volume_radii = np.linalg.norm(volume, axis=1)
        balls.append(
            {
                "dimension": dimension,
                "steps": steps,
                "second_moment": float(np.mean(draws**2)),
                "second_moment_exact": 1.0 / (dimension + 2.0),
                "volume_second_moment": float(np.mean(volume**2)),
                "mean_radius_power": float(np.mean(radii**dimension)),
                "mean_radius_power_exact": 0.5,
                "volume_mean_radius_power": float(np.mean(volume_radii**dimension)),
                "autocorrelation": lags,
                "thinned_by_20_autocorrelation_exact": ball_coordinate_autocorrelation(dimension, 20),
                "coordinate_ess": ess,
                "ar1_ess": ar1_ess,
            }
        )
        raw = rng.normal(size=(dimension, dimension))
        orthogonal, _ = np.linalg.qr(raw)
        eigenvalues = np.logspace(0.0, 4.0, dimension)
        precision = (orthogonal * eigenvalues) @ orthogonal.T
        ellipsoid = hit_and_run_ellipsoid(precision, steps, rng)
        root = (orthogonal * np.sqrt(eigenvalues)) @ orthogonal.T
        whitened = ellipsoid @ root
        ellipsoids.append(
            {
                "dimension": dimension,
                "condition_number": float(eigenvalues.max() / eigenvalues.min()),
                "whitened_second_moment": float(np.mean(whitened**2)),
                "second_moment_exact": 1.0 / (dimension + 2.0),
                "lag1_measured": mean_coordinate_autocorrelation(whitened, 1),
                "lag1_exact": ball_coordinate_autocorrelation(dimension, 1),
                "lag20_measured": mean_coordinate_autocorrelation(whitened, 20),
                "lag20_exact": ball_coordinate_autocorrelation(dimension, 20),
            }
        )
        errors = []
        widths = []
        for _ in range(40):
            point = ellipsoid[int(rng.integers(0, steps))]
            direction = rng.normal(size=dimension)
            _low, closed_high = ellipsoid_chord_limits(point, direction, precision)
            bracketed, width = ball_bracket_ellipsoid_end(point, direction, precision)
            errors.append(abs(bracketed - closed_high))
            widths.append(width)
        brackets.append(
            {
                "dimension": dimension,
                "chords": 40,
                "max_endpoint_error": float(np.max(errors)),
                "max_bracket_width": float(np.max(widths)),
            }
        )
    covariance = covariance_ball_chain(2, 8000, rng, adapt_steps=600)
    hybrid, acceptance = hybrid_ball_chain(2, 8000, rng)
    return {
        "balls": balls,
        "ellipsoids": ellipsoids,
        "ellipsoid_brackets": brackets,
        "covariance_ball_second_moment": float(np.mean(covariance**2)),
        "hybrid_ball_second_moment": float(np.mean(hybrid**2)),
        "hybrid_ball_acceptance_rate": acceptance,
        "uniform_ball_second_moment_d2": 0.25,
        "note": (
            "On the unit ball, stationary random-direction hit-and-run has coordinate "
            "autocorrelation (1 - 1/d)^k. At dimension 160 and lag 20 this is about 0.882, "
            "so a thinned chain has low effective sample size under exact isotropic sampling."
        ),
    }


def _fit_record(fit) -> dict:
    return {
        "objective": fit.objective,
        "gradient_norm": fit.gradient_norm,
        "newton_decrement": fit.newton_decrement,
        "line_search_decrease": fit.line_search_decrease,
        "gap_upper_bound": fit.gap_upper_bound,
        "minimum_eigenvalue": fit.minimum_eigenvalue,
        "condition_number": fit.condition_number,
        "containing_radius": {f"{epsilon:.2f}": fit.containing_radius(epsilon) for epsilon in EPSILONS},
    }


def _boundary_starts(fit, epsilon: float, rng: np.random.Generator) -> list[torch.Tensor]:
    _eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    flat = eigenvectors[:, 0]
    starts = [fit.weights.clone()]
    for sign in (1.0, -1.0):
        chord = corrected_chord(fit, fit.weights, sign * flat, epsilon)
        starts.append(fit.weights + 0.9 * chord["high"] * _unit(sign * flat))
    direction = torch.tensor(rng.normal(size=fit.weights.numel()), dtype=torch.float64)
    chord = corrected_chord(fit, fit.weights, direction, epsilon)
    fraction = float(rng.random())
    position = chord["low"] + fraction * (chord["high"] - chord["low"])
    starts.append(fit.weights + position * _unit(direction))
    return starts


def chord_report(fit, epsilon: float, rng: np.random.Generator) -> dict:
    scale = whitener(fit.hessian)
    starts = _boundary_starts(fit, epsilon, rng)
    groups = {"center": (starts[0], CENTER_DIRECTIONS)}
    for index, start in enumerate(starts[1:], start=1):
        groups[f"dispersed_{index}"] = (start, BOUNDARY_DIRECTIONS)
    rows = []
    for origin, (point, count) in groups.items():
        for _ in range(count):
            gaussian = torch.tensor(rng.normal(size=point.numel()), dtype=torch.float64)
            direction = _unit(scale @ gaussian)
            record = audit_chord(fit, point, direction, epsilon)
            record["origin"] = origin
            rows.append(record)
    usable = [row for row in rows if not row.get("outside_ball")]
    capped = []
    errors = []
    widths = []
    slacks = []
    ball_limited = []
    beyond_cap = []
    for row in usable:
        for side in ("low", "high"):
            capped.append(bool(row[f"capped_{side}"]))
            errors.append(abs(row[f"error_{side}"]))
            widths.append(row[f"width_{side}"])
            slacks.append(row[f"slack_{side}"])
            ball_limited.append(bool(row[f"ball_limited_{side}"]))
            beyond_cap.append(abs(row[f"corrected_{side}"]) > 500.0)
    capped_errors = [error for error, flag in zip(errors, capped) if flag]
    free_errors = [error for error, flag in zip(errors, capped) if not flag]
    return {
        "epsilon": epsilon,
        "containing_radius": fit.containing_radius(epsilon),
        "chords": len(usable),
        "endpoints": len(capped),
        "capped_fraction": float(np.mean(capped)) if capped else None,
        "capped_error": _quantiles(capped_errors),
        "uncapped_error": _quantiles(free_errors),
        "bracket_width": _quantiles(widths),
        "endpoint_slack": _quantiles(slacks),
        "ball_limited_fraction": float(np.mean(ball_limited)) if ball_limited else None,
        "corrected_beyond_500_fraction": float(np.mean(beyond_cap)) if beyond_cap else None,
        "max_abs_endpoint_error": float(np.max(errors)) if errors else None,
    }


def _predict(fit, weights: torch.Tensor, features: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    scores = logits(features, weights, fit.identity)
    probabilities = torch.softmax(scores, dim=-1).mean(dim=0).detach().cpu().numpy()
    votes = vote_entropy(class_predictions(fit, weights, features), num_classes=probabilities.shape[1])
    return probabilities, votes


def _pair_agreement(probabilities: list[np.ndarray], scores: list[np.ndarray]) -> dict:
    variations = []
    correlations = []
    overlaps = []
    for left in range(len(scores)):
        for right in range(left + 1, len(scores)):
            variations.append(0.5 * float(np.abs(probabilities[left] - probabilities[right]).sum(axis=1).mean()))
            correlation = spearmanr(scores[left], scores[right]).correlation
            correlations.append(None if correlation is None or np.isnan(correlation) else float(correlation))
            left_top = set(np.argsort(scores[left])[-TOP_SET:].tolist())
            right_top = set(np.argsort(scores[right])[-TOP_SET:].tolist())
            overlaps.append(len(left_top & right_top) / len(left_top | right_top))
    finite = [value for value in correlations if value is not None]
    return {
        "mean_total_variation": float(np.mean(variations)) if variations else None,
        "mean_entropy_spearman": float(np.mean(finite)) if finite else None,
        "mean_top20_jaccard": float(np.mean(overlaps)) if overlaps else None,
    }


def _chain_summary(info: dict, draw) -> dict:
    slack = np.asarray(info["slack"], dtype=float)
    coordinate = np.asarray(info["coordinate"], dtype=float)
    ess = ess_diagnostic(coordinate)
    seconds = float(info["seconds"])
    return {
        "seconds": seconds,
        "steps": int(draw.steps),
        "retained": int(draw.weights.shape[0]),
        "fraction_inside_sublevel": float(draw.inside_sublevel.double().mean()),
        "quad_form_mean": float(draw.quad_form.mean()),
        "objective_max_ratio": float(draw.objective.max() / max(float(draw.objective.min()), 1e-12)),
        "slack": _quantiles(slack),
        "slack_below_1e-3": float(np.mean(slack < 1e-3)) if slack.size else None,
        "coordinate_ess": ess,
        "ess_per_second": None if ess["ess"] is None or seconds <= 0 else ess["ess"] / seconds,
        "bracket_width_max": info["bracket_width_max"],
        "endpoint_slack_min": info["endpoint_slack_min"],
        "endpoint_slack_max": info["endpoint_slack_max"],
        "ball_limited_fraction": info["ball_limited_fraction"],
        "mh_proposals": info["mh_proposals"],
        "mh_accepts": info["mh_accepts"],
        "mh_acceptance_rate": info["mh_acceptance_rate"],
        "coordinate_trace": coordinate,
        "slack_trace": slack,
    }


def sampler_report(fit, features: torch.Tensor, epsilon: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    starts = _boundary_starts(fit, epsilon, rng)
    _eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    coordinate = eigenvectors[:, 0]
    adapter = HitAndRunSampler(mode="hessian", adapt_steps=ADAPT_STEPS)
    started = time.perf_counter()
    scale, adapt_info = adapter.adapt_scale(fit, epsilon, rng)
    adapt_seconds = time.perf_counter() - started
    modes = {
        "hessian-hit-and-run": (HitAndRunSampler(burn=BURN, thin=THIN, mode="hessian"), None),
        "covariance-hit-and-run": (
            HitAndRunSampler(burn=BURN, thin=THIN, mode="covariance", adapt_steps=ADAPT_STEPS),
            scale,
        ),
        "hybrid-student-hit-and-run": (
            HitAndRunSampler(
                burn=BURN,
                thin=THIN,
                mode="hybrid",
                adapt_steps=ADAPT_STEPS,
                student_df=5.0,
                hybrid_probability=0.5,
            ),
            scale,
        ),
    }
    report = {
        "epsilon": epsilon,
        "burn": BURN,
        "thin": THIN,
        "retained": COUNT,
        "adaptation_seconds": adapt_seconds,
        "adaptation": adapt_info,
        "samplers": {},
    }
    steps = BURN + COUNT * THIN
    for name, (sampler, frozen) in modes.items():
        chains = []
        probabilities = []
        scores = []
        for chain_id, start in enumerate(starts):
            chain_rng = np.random.default_rng(seed + 1000 * (chain_id + 1) + {"hessian-hit-and-run": 1, "covariance-hit-and-run": 2, "hybrid-student-hit-and-run": 3}[name])
            draw, _trace, info = sampler.sample(
                fit,
                epsilon,
                COUNT,
                chain_rng,
                start=start,
                scale=frozen,
                coordinate=coordinate,
            )
            summary = _chain_summary(info, draw)
            probabilities_chain, score_chain = _predict(fit, draw.weights, features)
            summary["mean_entropy"] = float(score_chain.mean())
            chains.append(summary)
            probabilities.append(probabilities_chain)
            scores.append(score_chain)
            print(
                f"    {name} chain={chain_id} seconds={summary['seconds']:.1f} "
                f"inside={summary['fraction_inside_sublevel']:.3f} "
                f"ess={summary['coordinate_ess']['ess']}",
                flush=True,
            )
        coordinate_chains = [chain["coordinate_trace"] for chain in chains]
        slack_chains = [chain["slack_trace"] for chain in chains]
        for chain in chains:
            chain.pop("coordinate_trace")
            chain.pop("slack_trace")
        finite_rates = [
            chain["ess_per_second"] for chain in chains if chain["ess_per_second"] is not None
        ]
        acceptance_rates = [
            chain["mh_acceptance_rate"] for chain in chains if chain["mh_acceptance_rate"] is not None
        ]
        sampling_seconds = float(np.sum([chain["seconds"] for chain in chains]))
        report["samplers"][name] = {
            "chains": chains,
            "coordinate": _diagnostic_block(coordinate_chains),
            "slack": _diagnostic_block(slack_chains),
            "predictive_agreement": _pair_agreement(probabilities, scores),
            "mean_ess_per_second": float(np.mean(finite_rates)) if finite_rates else None,
            "sampling_seconds": sampling_seconds,
            "seconds_per_step": sampling_seconds / (CHAINS * steps),
            "estimated_seconds_committee_192": (sampling_seconds / (CHAINS * steps)) * (400 + 192 * 10),
            "mh_acceptance_rate": float(np.mean(acceptance_rates)) if acceptance_rates else None,
        }
    return report


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2))
    print(f"wrote {path}", flush=True)


def run_geometry(output_dir: Path) -> None:
    payload = geometry_report()
    _write(output_dir / "geometry.json", payload)


def run_probe(bundle_path: Path) -> None:
    bundle = torch.load(bundle_path, map_location="cpu")
    pool = feature_matrix(bundle, bundle["df_pool"])
    labels = bundle["df_pool"]["Y"].to_numpy()
    identity = bundle["identity"].to(dtype=torch.float64)
    labeled = nested_label_positions(labels, [40], seed=0)[40]
    fit = fit_center(pool[labeled], torch.tensor(labels[labeled], dtype=torch.long), identity, max_iter=80)
    sampler = HitAndRunSampler(burn=5, thin=1, mode="hessian")
    started = time.perf_counter()
    draw, _trace, info = sampler.sample(fit, PRIMARY_EPSILON, 20, np.random.default_rng(0))
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "dataset": bundle["dataset"],
                "objective": fit.objective,
                "gap_upper_bound": fit.gap_upper_bound,
                "containing_radius": fit.containing_radius(PRIMARY_EPSILON),
                "seconds": elapsed,
                "steps": draw.steps,
                "seconds_per_step": elapsed / draw.steps,
                "bracket_width_max": info["bracket_width_max"],
                "inside": float(draw.inside_sublevel.double().mean()),
            }
        ),
        flush=True,
    )


def run_study(bundles: list[Path], output_dir: Path) -> None:
    states = []
    for bundle_path in bundles:
        bundle = torch.load(bundle_path, map_location="cpu")
        pool = feature_matrix(bundle, bundle["df_pool"])
        labels = bundle["df_pool"]["Y"].to_numpy()
        identity = bundle["identity"].to(dtype=torch.float64)
        positions = nested_label_positions(labels, list(LABEL_COUNTS), seed=0)
        dataset_states = []
        for state_index, count in enumerate(LABEL_COUNTS):
            labeled = positions[count]
            print(f"{bundle['dataset']} labels={count}", flush=True)
            fit = fit_center(
                pool[labeled],
                torch.tensor(labels[labeled], dtype=torch.long),
                identity,
                max_iter=80,
            )
            record = _fit_record(fit)
            print(
                f"  objective={fit.objective:.6f} grad={fit.gradient_norm:.3e} "
                f"gap_upper={fit.gap_upper_bound:.3e} radius10={fit.containing_radius(0.10):.1f}",
                flush=True,
            )
            unlabeled = unlabeled_positions(len(labels), labeled)
            if len(unlabeled) <= PREDICT_ROWS:
                subset = unlabeled
            else:
                chosen = np.random.default_rng(20260301).choice(len(unlabeled), size=PREDICT_ROWS, replace=False)
                subset = unlabeled[chosen]
            features = pool[subset]
            chords = {}
            for epsilon in EPSILONS:
                chords[f"{epsilon:.2f}"] = chord_report(
                    fit, epsilon, np.random.default_rng(10_000 + 100 * state_index + int(epsilon * 1000))
                )
                print(
                    f"  chords epsilon={epsilon:.2f} capped={chords[f'{epsilon:.2f}']['capped_fraction']} "
                    f"max_error={chords[f'{epsilon:.2f}']['max_abs_endpoint_error']}",
                    flush=True,
                )
            epsilons = EPSILONS if count in (40, 200) else (PRIMARY_EPSILON,)
            sweeps = []
            for epsilon in epsilons:
                print(f"  samplers epsilon={epsilon:.2f}", flush=True)
                sweeps.append(
                    sampler_report(
                        fit,
                        features,
                        epsilon,
                        seed=50_000 + 1000 * state_index + int(epsilon * 1000),
                    )
                )
            dataset_states.append(
                {
                    "dataset": bundle["dataset"],
                    "label_count": count,
                    "fit": record,
                    "chords": chords,
                    "samplers": sweeps,
                }
            )
            states.append(dataset_states[-1])
            _write(output_dir / f"{bundle['dataset']}_{count}.json", dataset_states[-1])
        _write(
            output_dir / f"{bundle['dataset']}.json",
            {"dataset": bundle["dataset"], "budget": bundle.get("budget"), "states": dataset_states},
        )
    _write(
        output_dir / "comparison.json",
        {
            "pilot_paused": True,
            "target": "uniform on the exact sublevel set {f <= (1+epsilon) f_hat}",
            "states": states,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["geometry", "probe", "study"], required=True)
    parser.add_argument("--bundle", action="append", default=[])
    parser.add_argument("--output-dir", default="results/study_vision_continuous/sampler_followup")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if args.phase == "geometry":
        run_geometry(output_dir)
    elif args.phase == "probe":
        run_probe(Path(args.bundle[0]))
    else:
        run_study([Path(path) for path in args.bundle], output_dir)


if __name__ == "__main__":
    main()
