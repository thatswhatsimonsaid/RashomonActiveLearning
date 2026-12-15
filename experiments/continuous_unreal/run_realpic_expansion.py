"""REALPIC trajectories from 40 to 500 labels.

Original acquisition rules use the locked random streams, so a from-scratch
replay reproduces the locked selected rows. Added rules use the expansion
stream. Files are written only under ``realpic_expansion``. A killed job
resumes from the generator state stored after the last finished query.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import json_ready, nested_label_positions, unlabeled_positions
from experiments.continuous_unreal.realpic_acquire import (
    bald_acquisition_scores,
    log_volume,
    quad_forms,
    sample_weights,
)
from experiments.continuous_unreal.realpic_expansion_plan import (
    BALD_TEMPERATURE,
    BREAL_MODE_SQUARED_RADIUS,
    DIVERSITY_LABELS,
    EXPANSION_ID,
    INITIAL_LABELS,
    ORIGINAL_METHODS,
    PRIMARY_EPSILON,
    QUERY_COUNT,
    RUNTIME_CONFIGURATION,
    committee_size,
    expansion_bundle_path,
    expansion_trajectory_dir,
    launched_methods,
)
from experiments.continuous_unreal.realpic_expansion_plan import assert_expansion_path
from experiments.continuous_unreal.replication_plan import (
    BOOTSTRAP_COMMITTEE,
    DENSE_COMMITTEE,
    MASKED_COMMITTEE,
    QUAD_TOLERANCE,
    acquisition_seed,
    bundle_path,
    initial_seed,
    stream_seed,
)
from experiments.continuous_unreal.run_quadratic_replication import load_replicate
from experiments.continuous_unreal.run_quadratic_trajectories import (
    committee_scores,
    draw_committee,
    fit_head,
    predict_scores,
    system_inverse,
)
from src.utils.acquisition import choose_maximum
from src.utils.quadratic_acquire import ridge_leverage, score_margins
from src.utils.realpic_geometry import (
    effective_committee_size,
    kcenter_scores,
    pairwise_hamming,
    prediction_signature_counts,
    update_kcenter,
)

CLASSES = 10


def expansion_seed(dataset: str, replicate: int, al_seed: int, kind: str, method: str) -> int:
    if method in ORIGINAL_METHODS:
        return acquisition_seed(dataset, replicate, al_seed, kind, method)
    return stream_seed("acquire", EXPANSION_ID, dataset, replicate, al_seed, kind, method)


def generator_state(rng: np.random.Generator) -> dict:
    return json_ready(rng.bit_generator.state)


def restore_generator(payload: dict) -> np.random.Generator:
    rng = np.random.default_rng(0)
    rng.bit_generator.state = payload
    return rng


def bundle_file(root: Path, dataset: str, replicate: int) -> Path:
    if replicate < 4:
        return root / bundle_path(dataset, replicate)
    path = root / expansion_bundle_path(dataset, replicate)
    assert_expansion_path(str(path))
    return path


def load_expansion_bundle(root: Path, dataset: str, replicate: int):
    path = bundle_file(root, dataset, replicate)
    if replicate < 4:
        return load_replicate(root, dataset, replicate)
    if not path.is_file():
        raise FileNotFoundError(f"missing expansion bundle {path}")
    bundle = torch.load(path, map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    pool_features = bundle["pool_features"].to(dtype=torch.float64)
    test_features = bundle["test_features"].to(dtype=torch.float64)
    pool_labels = bundle["pool_labels"].detach().cpu().numpy().astype(int)
    test_labels = bundle["test_labels"].detach().cpu().numpy().astype(int)
    if pool_features.shape[0] != 1000 or test_features.shape != (test_labels.shape[0], pool_features.shape[1]):
        raise RuntimeError(f"unexpected bundle shapes for {dataset} replicate {replicate}")
    return bundle, identity, pool_features, pool_labels, test_features, test_labels


def evaluate_head(kind, weights, identity, features, labels) -> tuple[float, float, np.ndarray]:
    scores = predict_scores(kind, weights, identity, features)
    predicted = scores.argmax(dim=-1).detach().cpu().numpy()
    one_hot = torch.nn.functional.one_hot(torch.as_tensor(labels, dtype=torch.long), num_classes=CLASSES).to(
        dtype=scores.dtype
    )
    mse = float(((scores - one_hot) ** 2).sum(dim=-1).mean())
    return float(np.mean(predicted == labels)), mse, predicted


def reference_predictions(root: Path, dataset: str, replicate: int, kind: str, identity, pool_features, pool_labels, test_features):
    path = root / "results/study_vision_continuous/realpic_expansion/reference" / f"{dataset}_replicate{replicate}_{kind}.npy"
    assert_expansion_path(str(path))
    if path.is_file():
        return np.load(path)
    fit = fit_head(kind, pool_features, pool_labels, identity)
    _accuracy, _mse, predicted = evaluate_head(kind, fit.weights, identity, test_features, np.zeros(test_features.shape[0], dtype=int))
    if path.is_file():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each seed-job can fit this reference at the same time. A private temp name
    # keeps one replace from moving another process's file.
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.writing.npy")
    np.save(temporary, predicted.astype(np.int16))
    try:
        if not path.is_file():
            temporary.replace(path)
        else:
            temporary.unlink(missing_ok=True)
    except FileNotFoundError:
        if not path.is_file():
            raise
    return np.load(path)


def hard_committee_labels(kind, weights, identity, features) -> np.ndarray:
    blocks = []
    for start in range(0, int(weights.shape[0]), 64):
        predicted = predict_scores(kind, weights[start : start + 64], identity, features)
        blocks.append(predicted.argmax(dim=-1).detach().cpu().numpy().astype(np.int16))
    return np.concatenate(blocks, axis=0)


def diversity_report(kind, weights, identity, features) -> dict:
    labels = hard_committee_labels(kind, weights, identity, features)
    members = int(labels.shape[0])
    take = min(512, members)
    indices = np.asarray([int(i * members / take) for i in range(take)], dtype=int)
    counts = prediction_signature_counts(labels)
    return {
        "members": members,
        "pairwise_hamming": pairwise_hamming(labels, indices) if take >= 2 else None,
        "unique_signatures": int(counts.size),
        "predictive_effective_size": effective_committee_size(counts),
        "hamming_members": int(take),
    }


def method_law(method: str):
    if method == "ordinary_bootstrap":
        return None, False, "bootstrap"
    if method == "anchored_bootstrap":
        return None, True, "bootstrap"
    if method.startswith("quadratic_eps"):
        return float(method.split("eps")[1]), None, "uniform"
    if method == "gaussian_qbc":
        return PRIMARY_EPSILON, None, "gaussian_vote"
    if method == "gaussian_head_bald":
        return PRIMARY_EPSILON, None, "gaussian_bald"
    if method == "rashomon_bald":
        return PRIMARY_EPSILON, None, "rashomon_bald"
    if method == "breal":
        return PRIMARY_EPSILON, None, "breal"
    if method == "coreset":
        return None, None, "coreset"
    return None, None, "point"


def _committee_count(kind: str, method: str) -> int:
    if method in {"ordinary_bootstrap", "anchored_bootstrap"}:
        return BOOTSTRAP_COMMITTEE
    if kind == "masked":
        return MASKED_COMMITTEE
    return DENSE_COMMITTEE


def select_query(
    kind: str,
    method: str,
    fit,
    identity,
    pool_features,
    labeled_index: np.ndarray,
    labeled_labels: np.ndarray,
    unlabeled: np.ndarray,
    rng: np.random.Generator,
    core_distances: np.ndarray | None,
) -> dict:
    epsilon, anchored, law = method_law(method)
    unlabeled_features = pool_features[unlabeled]
    started = time.perf_counter()
    weights = None
    outside = None
    disagreement = None
    if law == "point" and method == "random":
        choice = int(rng.integers(0, unlabeled.shape[0]))
        ties, margin = 1, 0.0
        committee_seconds = 0.0
        score_seconds = 0.0
    elif law == "point" and method == "margin":
        committee_seconds = 0.0
        scored_at = time.perf_counter()
        gaps = score_margins(predict_scores(kind, fit.weights, identity, unlabeled_features))
        choice, ties, margin = choose_maximum((-gaps).detach().cpu().numpy(), rng)
        score_seconds = time.perf_counter() - scored_at
    elif law == "point" and method == "leverage":
        committee_seconds = 0.0
        scored_at = time.perf_counter()
        gains = ridge_leverage(unlabeled_features, system_inverse(kind, fit))
        choice, ties, margin = choose_maximum(gains.detach().cpu().numpy(), rng)
        score_seconds = time.perf_counter() - scored_at
    elif law == "coreset":
        if core_distances is None:
            distances = kcenter_scores(pool_features.detach().cpu().numpy(), labeled_index)
        else:
            distances = core_distances
        committee_seconds = 0.0
        scored_at = time.perf_counter()
        choice, ties, margin = choose_maximum(np.asarray(distances[unlabeled], dtype=float), rng)
        score_seconds = time.perf_counter() - scored_at
    elif law == "bootstrap":
        count = _committee_count(kind, method)
        weights, _committee = draw_committee(
            kind, fit, pool_features[labeled_index], labeled_labels, epsilon, anchored, count, rng
        )
        committee_seconds = time.perf_counter() - started
        scores, disagreement = committee_scores(kind, weights, identity, unlabeled_features)
        choice, ties, margin = choose_maximum(scores, rng)
        score_seconds = time.perf_counter() - started - committee_seconds
    else:
        count = _committee_count(kind, method)
        sampler = {"uniform": "uniform", "gaussian_vote": "gaussian", "gaussian_bald": "gaussian", "rashomon_bald": "uniform", "breal": "breal"}[law]
        if law == "uniform":
            weights, committee = draw_committee(
                kind, fit, pool_features[labeled_index], labeled_labels, epsilon, anchored, count, rng
            )
            outside = float((committee["quad_form"] > 2).to(dtype=torch.float64).mean()) if committee is not None else None
        else:
            weights = sample_weights(kind, fit, float(epsilon), count, rng, sampler)
            forms = quad_forms(kind, fit, weights, float(epsilon))
            outside = float((forms > 2.0).to(dtype=torch.float64).mean())
            if sampler in {"uniform", "breal"} and float(forms.max()) > 2.0 + QUAD_TOLERANCE:
                raise RuntimeError(f"{kind} {method} left the ellipsoid; max quadratic form {float(forms.max())}")
        committee_seconds = time.perf_counter() - started
        if law in {"gaussian_bald", "rashomon_bald"}:
            scores = bald_acquisition_scores(kind, weights, identity, unlabeled_features, BALD_TEMPERATURE)
        else:
            scores, disagreement = committee_scores(kind, weights, identity, unlabeled_features)
        choice, ties, margin = choose_maximum(np.asarray(scores, dtype=float), rng)
        score_seconds = time.perf_counter() - started - committee_seconds
    return {
        "choice": int(choice),
        "ties": int(ties),
        "margin": float(margin),
        "weights": weights,
        "outside_ellipsoid_fraction": outside,
        "disagreement": None if disagreement is None else float(disagreement),
        "committee_seconds": committee_seconds,
        "score_seconds": score_seconds,
        "core_distances": core_distances,
        "unlabeled": unlabeled,
    }


def _diversity_from_side_stream(
    kind, method, fit, identity, features, labeled_features, labeled_labels, dataset, replicate, al_seed, budget
) -> dict | None:
    """Diagnostic committee on its own stream, so the acquisition generator is unchanged."""
    if committee_size(kind, method) == 0:
        return None
    side = np.random.default_rng(
        stream_seed("diversity", EXPANSION_ID, dataset, replicate, al_seed, kind, method, int(budget))
    )
    count = _committee_count(kind, method)
    epsilon, anchored, law = method_law(method)
    if law == "bootstrap":
        weights, _committee = draw_committee(kind, fit, labeled_features, labeled_labels, None, anchored, count, side)
        return diversity_report(kind, weights, identity, features)
    sampler = {
        "uniform": "uniform",
        "gaussian_vote": "gaussian",
        "gaussian_bald": "gaussian",
        "rashomon_bald": "uniform",
        "breal": "breal",
    }[law]
    tolerance = float(epsilon) if epsilon is not None else PRIMARY_EPSILON
    weights = sample_weights(kind, fit, tolerance, count, side, sampler)
    return diversity_report(kind, weights, identity, features)


def read_progress(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def run_trajectory(
    root: Path,
    dataset: str,
    replicate: int,
    al_seed: int,
    kind: str,
    method: str,
    query_count: int = QUERY_COUNT,
    destination: Path | None = None,
) -> dict:
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, test_features, test_labels = load_expansion_bundle(
        root, dataset, replicate
    )
    initial = nested_label_positions(
        pool_labels, [INITIAL_LABELS], seed=initial_seed(dataset, replicate, al_seed)
    )[INITIAL_LABELS]
    if destination is None:
        destination = root / expansion_trajectory_dir(dataset, replicate) / f"seed{al_seed}_{kind}_{method}.json"
    assert_expansion_path(str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        existing = json.loads(destination.read_text())
        if existing.get("complete") and int(existing.get("query_count", -1)) == int(query_count):
            print(f"keep {destination}", flush=True)
            return existing
    progress_path = destination.with_suffix(".jsonl")
    done = read_progress(progress_path)
    labeled = [int(index) for index in initial]
    for row in done:
        if "selected_pool_row" in row:
            labeled.append(int(row["selected_pool_row"]))
    stream = expansion_seed(dataset, replicate, al_seed, kind, method)
    if done and "generator_state" in done[-1]:
        rng = restore_generator(done[-1]["generator_state"])
    else:
        rng = np.random.default_rng(stream)
        done = []
    reference = reference_predictions(
        root, dataset, replicate, kind, identity, pool_features, pool_labels, test_features
    )
    core_distances = None
    if method == "coreset" and done:
        core_distances = kcenter_scores(pool_features.detach().cpu().numpy(), np.asarray(labeled, dtype=int))
    history = list(done)
    if done:
        progress_path.write_text("".join(json.dumps(json_ready(row)) + "\n" for row in done))
    initial_volume = history[0]["log_volume"] if history else None
    progress_handle = progress_path.open("a")
    try:
        while True:
            step = len(history)
            if step > query_count:
                break
            labeled_index = np.asarray(labeled, dtype=int)
            fit_started = time.perf_counter()
            fit = fit_head(kind, pool_features[labeled_index], pool_labels[labeled_index], identity)
            fit_seconds = time.perf_counter() - fit_started
            eval_started = time.perf_counter()
            accuracy, mse, predicted = evaluate_head(kind, fit.weights, identity, test_features, test_labels)
            evaluate_seconds = time.perf_counter() - eval_started
            budget = INITIAL_LABELS + step
            volume_epsilon, _anchored, _law = method_law(method)
            volume = float(log_volume(kind, fit, PRIMARY_EPSILON if volume_epsilon is None else float(volume_epsilon)))
            if initial_volume is None:
                initial_volume = volume
            record = {
                "labels": int(budget),
                "accuracy": accuracy,
                "mse": mse,
                "objective": float(fit.objective),
                "log_volume": volume,
                "log_volume_change": volume - float(initial_volume),
                "reference_agreement": float(np.mean(predicted == reference)),
                "fit_seconds": fit_seconds,
                "evaluate_seconds": evaluate_seconds,
                "committee_seconds": 0.0,
                "score_seconds": 0.0,
                "outside_ellipsoid_fraction": None,
            }
            if step == query_count:
                if budget in DIVERSITY_LABELS:
                    record["diversity"] = _diversity_from_side_stream(
                    kind,
                    method,
                    fit,
                    identity,
                    pool_features,
                    pool_features[labeled_index],
                    pool_labels[labeled_index],
                    dataset,
                    replicate,
                    al_seed,
                    budget,
                )
                record["generator_state"] = generator_state(rng)
                history.append(record)
                progress_handle.write(json.dumps(json_ready(record)) + "\n")
                progress_handle.flush()
                os.fsync(progress_handle.fileno())
                break
            unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
            selected_draw = select_query(
                kind,
                method,
                fit,
                identity,
                pool_features,
                labeled_index,
                pool_labels[labeled_index],
                unlabeled,
                rng,
                core_distances,
            )
            if method == "coreset":
                chosen_row = int(unlabeled[selected_draw["choice"]])
                if core_distances is None:
                    core_distances = kcenter_scores(pool_features.detach().cpu().numpy(), labeled_index)
                core_distances = update_kcenter(core_distances, pool_features.detach().cpu().numpy(), chosen_row)
            record["committee_seconds"] = selected_draw["committee_seconds"]
            record["score_seconds"] = selected_draw["score_seconds"]
            record["outside_ellipsoid_fraction"] = selected_draw["outside_ellipsoid_fraction"]
            record["ties"] = selected_draw["ties"]
            record["selection_margin"] = selected_draw["margin"]
            selected = int(unlabeled[selected_draw["choice"]])
            record["selected_pool_row"] = selected
            record["selected_class"] = int(pool_labels[selected])
            if selected_draw["disagreement"] is not None:
                record["disagreement"] = selected_draw["disagreement"]
            if budget in DIVERSITY_LABELS and selected_draw["weights"] is not None:
                record["diversity"] = diversity_report(kind, selected_draw["weights"], identity, pool_features[unlabeled])
            record["generator_state"] = generator_state(rng)
            history.append(record)
            progress_handle.write(json.dumps(json_ready(record)) + "\n")
            progress_handle.flush()
            os.fsync(progress_handle.fileno())
            labeled.append(selected)
            del selected_draw
            if step % 20 == 0:
                print(
                    f"{dataset} r{replicate} seed {al_seed} {kind} {method} labels {budget} "
                    f"fit {fit_seconds:.3f}s committee {record['committee_seconds']:.3f}s "
                    f"score {record['score_seconds']:.3f}s",
                    flush=True,
                )
    finally:
        progress_handle.close()
    payload = {
        "complete": True,
        "plan": EXPANSION_ID,
        "locked_plan": "vreal-replication-v1",
        "dataset": dataset,
        "replicate": int(replicate),
        "al_seed": int(al_seed),
        "head": kind,
        "method": method,
        "method_label": {
            "gaussian_head_bald": "Gaussian-head BALD",
            "rashomon_bald": "Rashomon-BALD",
        }.get(method, method),
        "query_count": int(query_count),
        "initial_labels": INITIAL_LABELS,
        "final_labels": INITIAL_LABELS + int(query_count),
        "initial_labeled_positions": [int(index) for index in initial],
        "acquisition_stream": int(stream),
        "bald_temperature": BALD_TEMPERATURE,
        "bald_mapping": "softmax of quadratic scores at temperature 1; not a Bayesian neural-network posterior",
        "breal_mode_squared_radius": BREAL_MODE_SQUARED_RADIUS,
        "breal_alpha": "dimension - 1",
        "horizon_sentinel": 501,
        "horizon_sentinel_meaning": (
            "501 means a milestone was not attained by label 500. It is not an observed labeling requirement."
        ),
        "runtime_configuration": {
            **RUNTIME_CONFIGURATION,
            "committee_size": int(committee_size(kind, method)),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "history": history,
    }
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(json_ready(payload)))
    temporary.replace(destination)
    progress_path.unlink(missing_ok=True)
    print(f"wrote {destination}", flush=True)
    return payload


def run_seed(root: Path, dataset: str, replicate: int, al_seed: int, query_count: int = QUERY_COUNT) -> None:
    for method in launched_methods():
        for kind in ("masked", "dense"):
            run_trajectory(root, dataset, replicate, al_seed, kind, method, query_count)


def main() -> None:
    import argparse
    import os as _os

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--dataset-index", type=int, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--query-count", type=int, default=QUERY_COUNT)
    args = parser.parse_args()
    from experiments.continuous_unreal.realpic_expansion_plan import expansion_trajectory_task

    dataset, replicate, al_seed = expansion_trajectory_task(args.dataset_index, args.task)
    print(
        f"REALPIC dataset={dataset} replicate={replicate} seed={al_seed} queries={args.query_count} "
        f"threads={_os.environ.get('OMP_NUM_THREADS', '')}",
        flush=True,
    )
    run_seed(Path(args.root), dataset, replicate, al_seed, args.query_count)
    print("REALPIC_SEED_OK", dataset, replicate, al_seed, flush=True)


if __name__ == "__main__":
    main()
