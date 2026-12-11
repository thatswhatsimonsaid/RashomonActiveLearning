"""Diagnostic committees for predictive redundancy.

This replays saved labeled sets and acquisition seeds. It writes under
``quadratic_replication/clustered_diagnostics`` and does not edit trajectories.
A budget of 40 is the first draw from the acquisition stream, so it is the
historical committee. Later budgets are historical only when the replay's
selected pool row matches the saved trajectory at every earlier step.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.replication_plan import (
    BOOTSTRAP_COMMITTEE,
    DENSE_COMMITTEE,
    INITIAL_LABELS,
    MASKED_COMMITTEE,
    acquisition_seed,
    assert_writable,
    initial_seed,
    stream_seed,
)
from experiments.continuous_unreal.run_quadratic_replication import (
    draw_committee,
    load_replicate,
    method_table,
    predict_scores,
    write_json,
)
from experiments.continuous_unreal.run_quadratic_trajectories import fit_head
from experiments.continuous_unreal.common import nested_label_positions, unlabeled_positions
from src.utils.acquisition import choose_maximum
from src.utils.predictive_equivalence import (
    cluster_at_deltas,
    cluster_weights,
    compare_scores,
    finite_pair_disagreement,
    redundancy_summary,
    score_weighting,
    uniform_weights,
)

# 0.10 and 0.15 were added after the first reconstructed committee had a median
# Hamming distance near 0.11, so every prespecified cut was a set of singletons.
# They are exploratory distance cuts, not thresholds chosen from test accuracy.
DELTAS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15)
DIAGNOSTIC_DATASETS = ("cifar10", "kmnist", "imagewoof")
REPLAY_METHODS = ("ordinary_bootstrap", "anchored_bootstrap", "quadratic_eps0.10")
RECORD_BUDGETS = (40, 60, 100, 150, 199)


def output_dir(root: Path) -> Path:
    return root / "results/study_vision_continuous/quadratic_replication/clustered_diagnostics"


def committee_count(head: str, epsilon) -> int:
    if epsilon is None:
        return BOOTSTRAP_COMMITTEE if head == "dense" else MASKED_COMMITTEE
    return MASKED_COMMITTEE if head == "masked" else DENSE_COMMITTEE


def predict_classes(kind: str, weights, identity, features, chunk: int = 128) -> np.ndarray:
    members = int(weights.shape[0])
    predicted = np.empty((members, int(features.shape[0])), dtype=np.int16)
    for start in range(0, members, chunk):
        scores = predict_scores(kind, weights[start : start + chunk], identity, features)
        predicted[start : start + chunk] = scores.argmax(dim=-1).detach().cpu().numpy()
    return predicted


def analyze(predictions: np.ndarray, unlabeled: np.ndarray, deltas: tuple[float, ...] = DELTAS) -> dict:
    """Cluster on the full pool and, separately, on the still-unlabeled rows."""
    references = {
        "full_pool": predictions,
        "unlabeled_pool": predictions[:, unlabeled],
    }
    reports = {}
    uniform = score_weighting(predictions[:, unlabeled], uniform_weights(predictions.shape[0]))
    for name, matrix in references.items():
        started = time.perf_counter()
        tracemalloc.start()
        summary = redundancy_summary(matrix, deltas)
        labels = cluster_at_deltas(matrix, deltas)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        schemes = {"standard": uniform}
        comparisons = {}
        for delta, member_labels in labels.items():
            scheme = "unique" if delta == 0.0 else f"clustered_{delta:.3f}"
            scored = score_weighting(predictions[:, unlabeled], cluster_weights(member_labels))
            schemes[scheme] = {
                "mean_entropy": scored["mean_entropy"],
                "mean_independent_disagreement": scored["mean_independent_disagreement"],
                "tie_count": scored["tie_count"],
                "deterministic_choice": int(unlabeled[scored["deterministic_choice"]]),
            }
            comparisons[scheme] = compare_scores(uniform["scores"], scored["scores"])
            comparisons[scheme]["deterministic_query_changed"] = bool(
                schemes[scheme]["deterministic_choice"] != int(unlabeled[uniform["deterministic_choice"]])
            )
        reports[name] = {
            "redundancy": summary,
            "standard_mean_entropy": uniform["mean_entropy"],
            "standard_mean_independent_disagreement": uniform["mean_independent_disagreement"],
            "standard_mean_finite_pair_disagreement": float(np.mean(finite_pair_disagreement(predictions[:, unlabeled]))),
            "standard_tie_count": uniform["tie_count"],
            "schemes": {key: value for key, value in schemes.items() if key != "standard"},
            "versus_standard": comparisons,
            "cluster_seconds": time.perf_counter() - started,
            "cluster_peak_bytes": int(peak),
        }
    reports["standard_deterministic_pool_row"] = int(unlabeled[uniform["deterministic_choice"]])
    return reports


def saved_history(root: Path, dataset: str, replicate: int, al_seed: int, head: str, method: str) -> dict:
    path = (
        root
        / "results/study_vision_continuous/quadratic_replication"
        / dataset
        / f"replicate{replicate}"
        / f"seed{al_seed}_{head}_{method}.json"
    )
    payload = json.loads(path.read_text())
    return payload


def draw_and_predict(kind, fit, features, labels, epsilon, anchored, count, rng, identity, pool_features) -> tuple[np.ndarray, float, float]:
    started = time.perf_counter()
    weights, _committee = draw_committee(kind, fit, features, labels, epsilon, anchored, count, rng)
    draw_seconds = time.perf_counter() - started
    started = time.perf_counter()
    predictions = predict_classes(kind, weights, identity, pool_features)
    return predictions, draw_seconds, time.perf_counter() - started


def record_budget(
    root: Path,
    dataset: str,
    replicate: int,
    al_seed: int,
    head: str,
    method: str,
    epsilon,
    budget: int,
    predictions: np.ndarray,
    unlabeled: np.ndarray,
    draw_seconds: float,
    predict_seconds: float,
    sample: str,
    saved_row: dict | None,
    historical_choice: int | None,
    historical_ties: int | None,
) -> None:
    analysis = analyze(predictions, unlabeled)
    matches = None
    if saved_row is not None and historical_choice is not None:
        matches = int(historical_choice) == int(saved_row["selected_pool_row"])
    payload = {
        "dataset": dataset,
        "replicate": replicate,
        "al_seed": al_seed,
        "head": head,
        "method": method,
        "epsilon": None if epsilon is None else float(epsilon),
        "budget": int(budget),
        "sample": sample,
        "members": int(predictions.shape[0]),
        "pool_size": int(predictions.shape[1]),
        "unlabeled": int(unlabeled.size),
        "draw_seconds": draw_seconds,
        "predict_seconds": predict_seconds,
        "historical_query_matches_saved": matches,
        "historical_tie_count": historical_ties,
        "saved_selected_pool_row": None if saved_row is None else int(saved_row["selected_pool_row"]),
        "analysis": analysis,
        "test_inputs_used": False,
        "candidate_labels_used": False,
    }
    destination = output_dir(root) / f"{dataset}_r{replicate}_s{al_seed}_{head}_{method}_n{budget}_{sample}.json"
    write_json(destination, payload)
    print(
        f"{dataset} {head} {method} n={budget} {sample} "
        f"unique={analysis['full_pool']['redundancy']['unique_signatures']}/{payload['members']} "
        f"match={matches}",
        flush=True,
    )


def replay_arm(root: Path, dataset: str, replicate: int, al_seed: int, head: str, method: str, epsilon, anchored, budgets: tuple[int, ...]) -> None:
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, dataset, replicate)
    saved = saved_history(root, dataset, replicate, al_seed, head, method)
    labeled = [int(index) for index in saved["initial_labeled_positions"]]
    recomputed = nested_label_positions(
        pool_labels, [INITIAL_LABELS], seed=initial_seed(dataset, replicate, al_seed)
    )[INITIAL_LABELS]
    if not np.array_equal(recomputed, np.asarray(labeled, dtype=int)):
        raise RuntimeError(f"saved initial labels do not match the initial stream for {dataset} {head} {method}")
    rng = np.random.default_rng(acquisition_seed(dataset, replicate, al_seed, head, method))
    count = committee_count(head, epsilon)
    by_budget = {int(row["labels"]): row for row in saved["history"]}
    last = max(budgets)
    for step in range((last - INITIAL_LABELS) + 1):
        budget = INITIAL_LABELS + step
        labeled_index = np.asarray(labeled, dtype=int)
        fit = fit_head(head, pool_features[labeled_index], pool_labels[labeled_index], identity)
        unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
        predictions, draw_seconds, predict_seconds = draw_and_predict(
            head,
            fit,
            pool_features[labeled_index],
            pool_labels[labeled_index],
            epsilon,
            anchored,
            count,
            rng,
            identity,
            pool_features,
        )
        uniform = score_weighting(predictions[:, unlabeled], uniform_weights(predictions.shape[0]))
        choice, ties, _margin = choose_maximum(uniform["scores"], rng)
        selected = int(unlabeled[choice])
        saved_row = by_budget.get(budget)
        if budget in budgets:
            record_budget(
                root,
                dataset,
                replicate,
                al_seed,
                head,
                method,
                epsilon,
                budget,
                predictions,
                unlabeled,
                draw_seconds,
                predict_seconds,
                "historical",
                saved_row,
                selected,
                ties,
            )
        if saved_row is None or int(saved_row.get("selected_pool_row", -1)) != selected:
            raise RuntimeError(
                f"replay diverged at {dataset} {head} {method} budget {budget}: "
                f"got {selected}, saved {None if saved_row is None else saved_row.get('selected_pool_row')}"
            )
        labeled.append(selected)
        del predictions


def first_only(root: Path, dataset: str, replicate: int, al_seed: int, head: str, method: str, epsilon, anchored) -> None:
    replay_arm(root, dataset, replicate, al_seed, head, method, epsilon, anchored, (INITIAL_LABELS,))


def size_sweep(root: Path, dataset: str, head: str, method: str, epsilon, anchored, sizes: tuple[int, ...]) -> None:
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, dataset, 0)
    saved = saved_history(root, dataset, 0, 0, head, method)
    labeled = np.asarray(saved["initial_labeled_positions"], dtype=int)
    fit = fit_head(head, pool_features[labeled], pool_labels[labeled], identity)
    unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
    for size in sizes:
        rng = np.random.default_rng(stream_seed("clustered-diagnostic-size", dataset, 0, 0, head, method, size))
        predictions, draw_seconds, predict_seconds = draw_and_predict(
            head, fit, pool_features[labeled], pool_labels[labeled], epsilon, anchored, size, rng, identity, pool_features
        )
        record_budget(
            root,
            dataset,
            0,
            0,
            head,
            method,
            epsilon,
            INITIAL_LABELS,
            predictions,
            unlabeled,
            draw_seconds,
            predict_seconds,
            f"size{size}",
            None,
            None,
            None,
        )


def method_lookup(name: str):
    for method, epsilon, anchored in method_table():
        if method == name:
            return epsilon, anchored
    raise KeyError(name)


def flatten_rows(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text())
        if "analysis" not in payload:
            continue
        for reference, block in payload["analysis"].items():
            if reference not in {"full_pool", "unlabeled_pool"}:
                continue
            redundancy = block["redundancy"]
            base = {
                "dataset": payload["dataset"],
                "replicate": payload["replicate"],
                "al_seed": payload["al_seed"],
                "head": payload["head"],
                "method": payload["method"],
                "epsilon": payload["epsilon"],
                "budget": payload["budget"],
                "sample": payload["sample"],
                "reference": reference,
                "members": payload["members"],
                "unique_signatures": redundancy["unique_signatures"],
                "unique_ratio": redundancy["unique_ratio"],
                "redundant_fraction": redundancy["redundant_fraction"],
                "max_signature_frequency": redundancy["max_signature_frequency"],
                "effective_signatures": redundancy["effective_signatures"],
                "pairwise_zero_fraction": redundancy["pairwise_zero_fraction"],
                "hamming_p50": redundancy["pairwise_hamming_quantiles"]["0.50"],
                "hamming_p95": redundancy["pairwise_hamming_quantiles"]["0.95"],
                "standard_mean_entropy": block["standard_mean_entropy"],
                "standard_pair_disagreement": block["standard_mean_finite_pair_disagreement"],
                "standard_independent_disagreement": block["standard_mean_independent_disagreement"],
                "draw_seconds": payload["draw_seconds"],
                "predict_seconds": payload["predict_seconds"],
                "cluster_seconds": block["cluster_seconds"],
                "cluster_peak_mb": block["cluster_peak_bytes"] / 1e6,
                "historical_query_matches_saved": payload["historical_query_matches_saved"],
            }
            for key, cluster in redundancy["clusters"].items():
                comparison = block["versus_standard"].get("unique" if cluster["delta"] == 0.0 else f"clustered_{cluster['delta']:.3f}", {})
                rows.append(
                    {
                        **base,
                        "delta": cluster["delta"],
                        "clusters": cluster["clusters"],
                        "max_cluster_size": cluster["max_cluster_size"],
                        "effective_clusters_model_weight": cluster["effective_clusters_under_model_weight"],
                        "max_within_hamming": cluster["max_within_cluster_hamming"],
                        "spearman": comparison.get("spearman"),
                        "top10_overlap": comparison.get("top_k_overlap"),
                        "query_set_changed": comparison.get("query_set_changed"),
                        "mean_absolute_entropy_change": comparison.get("mean_absolute_entropy_change"),
                        "fraction_scores_changed": comparison.get("fraction_scores_changed"),
                    }
                )
    return rows


def write_summary(directory: Path) -> None:
    rows = flatten_rows(directory)
    if not rows:
        return
    path = directory / "summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} rows {len(rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("first", "replay", "sizes", "summary"), required=True)
    parser.add_argument("--dataset", choices=DIAGNOSTIC_DATASETS)
    parser.add_argument("--head", choices=("masked", "dense"))
    parser.add_argument("--method")
    args = parser.parse_args()
    root = Path(args.root)
    directory = output_dir(root)
    assert_writable(str(directory / "summary.csv"))
    directory.mkdir(parents=True, exist_ok=True)
    if args.mode == "summary":
        write_summary(directory)
        return
    epsilon, anchored = method_lookup(args.method)
    if args.mode == "first":
        first_only(root, args.dataset, 0, 0, args.head, args.method, epsilon, anchored)
    elif args.mode == "replay":
        replay_arm(root, args.dataset, 0, 0, args.head, args.method, epsilon, anchored, RECORD_BUDGETS)
    elif args.mode == "sizes":
        sizes = (128, 256, 512, 1024, 2048) if args.head == "masked" else (1024, 8192)
        size_sweep(root, args.dataset, args.head, args.method, epsilon, anchored, sizes)
if __name__ == "__main__":
    main()
