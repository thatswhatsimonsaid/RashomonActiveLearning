"""Paired active learning on the 40-epoch representations.

The four approved arms reuse the locked initial labeled sets and the locked
acquisition seeds. Trajectories are written only under the sensitivity
directory. Diversity and geometry reads of the four-epoch bundles do not
rewrite those bundles or their trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import entropy

from experiments.continuous_unreal.common import json_ready, nested_label_positions
from experiments.continuous_unreal.replication_plan import (
    BOOTSTRAP_COMMITTEE,
    CLASSES,
    DENSE_COMMITTEE,
    EPSILONS,
    FINAL_LABELS,
    HEADS,
    INITIAL_LABELS,
    MASKED_COMMITTEE,
    PRETRAINING,
    PRIMARY_EPSILON,
    QUERY_COUNT,
    assert_writable,
    bundle_path,
    initial_seed,
    stream_seed,
    trajectory_dir,
)
from experiments.continuous_unreal.run_quadratic_replication import load_replicate, run_arm, write_json
from experiments.continuous_unreal.run_quadratic_trajectories import (
    STABILITY_SEEDS,
    draw_committee,
    fit_head,
    perturbation_energy,
    predictive_score_variance,
    predict_scores,
    stream,
)
from experiments.continuous_unreal.schedule_sensitivity import (
    COMMITTEE_METHODS,
    DIVERSITY_LABELS,
    GEOMETRY_LABELS,
    HAMMING_MEMBER_CAP,
    SENSITIVITY_DATASETS,
    SENSITIVITY_METHODS,
    median_pairwise_hamming,
    sensitivity_al_task,
    sensitivity_bundle_path,
    sensitivity_trajectory_dir,
)


METHOD_SPEC = {
    "random": (None, None),
    "ordinary_bootstrap": (None, False),
    "margin": (None, None),
    "quadratic_eps0.10": (PRIMARY_EPSILON, None),
}


def load_sensitivity(root: Path, dataset: str, replicate: int):
    path = root / sensitivity_bundle_path(dataset, replicate)
    if not path.is_file():
        raise FileNotFoundError(f"missing 40-epoch bundle {path}")
    bundle = torch.load(path, map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    pool_features = bundle["pool_features"].to(dtype=torch.float64)
    test_features = bundle["test_features"].to(dtype=torch.float64)
    pool_labels = bundle["pool_labels"].detach().cpu().numpy().astype(int)
    test_labels = bundle["test_labels"].detach().cpu().numpy().astype(int)
    if pool_features.shape[0] != 1000 or test_features.shape != (test_labels.shape[0], pool_features.shape[1]):
        raise RuntimeError(f"unexpected 40-epoch bundle shapes for {dataset} replicate {replicate}")
    if identity.shape != (CLASSES * 16, CLASSES):
        raise RuntimeError(f"40-epoch identity shape {tuple(identity.shape)} is not 16 prototypes per class")
    return bundle, identity, pool_features, pool_labels, test_features, test_labels


def locked_initial(root: Path, dataset: str, replicate: int, al_seed: int) -> list[int]:
    path = root / trajectory_dir(dataset, replicate) / f"seed{al_seed}_masked_random.json"
    payload = json.loads(path.read_text())
    if int(payload["query_count"]) != QUERY_COUNT:
        raise RuntimeError(f"locked control {path} is not a full trajectory")
    return [int(index) for index in payload["initial_labeled_positions"]]


def run_seed(root: Path, dataset: str, replicate: int, al_seed: int) -> None:
    torch.set_num_threads(4)
    if dataset not in SENSITIVITY_DATASETS or replicate not in (0, 1) or al_seed not in (0, 1):
        raise SystemExit("this runner only covers the approved sensitivity grid")
    _bundle, identity, pool_features, pool_labels, test_features, test_labels = load_sensitivity(root, dataset, replicate)
    initial = nested_label_positions(
        pool_labels,
        [INITIAL_LABELS],
        seed=initial_seed(dataset, replicate, al_seed),
    )[INITIAL_LABELS]
    control = locked_initial(root, dataset, replicate, al_seed)
    if [int(index) for index in initial] != control:
        raise RuntimeError("the 40-epoch initial labeled set does not match the locked four-epoch trajectory")
    destination = root / sensitivity_trajectory_dir(dataset, replicate)
    for method in SENSITIVITY_METHODS:
        epsilon, anchored = METHOD_SPEC[method]
        for kind in HEADS:
            path = destination / f"seed{al_seed}_{kind}_{method}.json"
            if path.is_file():
                payload = json.loads(path.read_text())
                if int(payload.get("query_count", -1)) == QUERY_COUNT and payload.get("schedule") == "epoch40":
                    print(f"keep {path}", flush=True)
                    continue
            payload = run_arm(
                kind,
                method,
                epsilon,
                anchored,
                dataset,
                replicate,
                al_seed,
                pool_features,
                pool_labels,
                identity,
                test_features,
                test_labels,
                initial,
                QUERY_COUNT,
                DENSE_COMMITTEE,
                BOOTSTRAP_COMMITTEE,
            )
            if payload["membership_failures"]:
                raise RuntimeError(f"membership failed for {path}")
            if payload["initial_labeled_positions"] != control:
                raise RuntimeError("written trajectory drifted from the locked initial set")
            payload["schedule"] = "epoch40"
            payload["epochs"] = 40
            payload["paired_control"] = "epoch4 locked trajectory, same split, seed, and initial labels"
            payload["pretraining"] = PRETRAINING[dataset]
            payload["final_labels"] = FINAL_LABELS
            write_json(path, payload)
    print("SENSITIVITY_SEED_DONE", dataset, replicate, al_seed, flush=True)


def labeled_at(payload: dict, budget: int) -> np.ndarray:
    labeled = [int(index) for index in payload["initial_labeled_positions"]]
    for row in payload["history"]:
        if int(row["labels"]) >= budget:
            break
        if "selected_pool_row" not in row:
            raise RuntimeError(f"history at {row.get('labels')} labels has no selected row")
        labeled.append(int(row["selected_pool_row"]))
    if len(labeled) != budget:
        raise RuntimeError(f"reconstructed {len(labeled)} labels at budget {budget}")
    return np.asarray(labeled, dtype=int)


def committee_size(kind: str, method: str) -> int:
    if method == "ordinary_bootstrap":
        return BOOTSTRAP_COMMITTEE if kind == "dense" else min(BOOTSTRAP_COMMITTEE, MASKED_COMMITTEE)
    if kind == "masked":
        return MASKED_COMMITTEE
    return DENSE_COMMITTEE


def snapshot(kind: str, weights: torch.Tensor, identity: torch.Tensor, features: torch.Tensor) -> dict:
    members = int(weights.shape[0])
    candidates = int(features.shape[0])
    counts = np.zeros((candidates, CLASSES), dtype=np.int32)
    keep_index = np.unique(np.linspace(0, members - 1, min(HAMMING_MEMBER_CAP, members)).astype(int))
    keep_set = set(int(index) for index in keep_index)
    kept = np.empty((len(keep_set), candidates), dtype=np.int16)
    kept_at = {}
    for start in range(0, members, 256):
        part = weights[start : start + 256]
        predicted = predict_scores(kind, part, identity, features).argmax(dim=-1).detach().cpu().numpy()
        flat = predicted.reshape(-1).astype(int)
        columns = np.broadcast_to(np.arange(candidates), predicted.shape).reshape(-1)
        np.add.at(counts, (columns, flat), 1)
        for offset, row in enumerate(predicted):
            member = start + offset
            if member in keep_set:
                kept_at[member] = row
    if len(kept_at) != len(keep_set):
        raise RuntimeError("the Hamming subsample missed a committee member")
    for slot, member in enumerate(keep_index):
        kept[slot] = kept_at[int(member)]
    probabilities = counts / members
    vote_entropy = entropy(probabilities.T)
    agreements = np.sum(counts * (counts - 1) / 2.0, axis=1)
    total_pairs = members * (members - 1) / 2.0
    disagreement = float(np.mean(1.0 - agreements / total_pairs))
    hamming = median_pairwise_hamming(kept, max_members=HAMMING_MEMBER_CAP)
    hamming["hamming_is_subsample"] = members > HAMMING_MEMBER_CAP
    hamming["committee_members"] = members
    return {
        "members": members,
        "mean_vote_entropy_nats": float(np.mean(vote_entropy)),
        "mean_disagreement": disagreement,
        **hamming,
        "pool_images": candidates,
    }


def diversity_for_bundle(
    root: Path,
    dataset: str,
    replicate: int,
    al_seed: int,
    schedule: str,
    identity,
    pool_features,
    pool_labels,
) -> list[dict]:
    if schedule == "epoch40":
        directory = root / sensitivity_trajectory_dir(dataset, replicate)
    elif schedule == "epoch4":
        directory = root / trajectory_dir(dataset, replicate)
    else:
        raise ValueError(schedule)
    rows = []
    for method in COMMITTEE_METHODS:
        epsilon, anchored = METHOD_SPEC[method]
        for kind in HEADS:
            path = directory / f"seed{al_seed}_{kind}_{method}.json"
            payload = json.loads(path.read_text())
            for budget in DIVERSITY_LABELS:
                labeled = labeled_at(payload, budget)
                fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
                rng = np.random.default_rng(
                    stream_seed(
                        "sensitivity-diversity",
                        schedule,
                        dataset,
                        replicate,
                        al_seed,
                        kind,
                        method,
                        budget,
                    )
                )
                weights, _committee = draw_committee(
                    kind,
                    fit,
                    pool_features[labeled],
                    pool_labels[labeled],
                    epsilon,
                    anchored,
                    committee_size(kind, method),
                    rng,
                )
                measured = snapshot(kind, weights, identity, pool_features)
                rows.append(
                    {
                        "dataset": dataset,
                        "replicate": int(replicate),
                        "al_seed": int(al_seed),
                        "schedule": schedule,
                        "head": kind,
                        "method": method,
                        "labels": int(budget),
                        "objective": float(fit.objective),
                        "draw": "fresh committee at the trajectory's labeled set; not a replay of the acquisition RNG",
                        **measured,
                    }
                )
                del weights
                print(
                    f"diversity {schedule} {dataset} r{replicate} s{al_seed} {kind} {method} labels {budget} "
                    f"entropy {measured['mean_vote_entropy_nats']:.4f} "
                    f"hamming {measured['median_pairwise_hamming']:.4f}",
                    flush=True,
                )
    return rows


def run_diversity(root: Path, dataset: str, replicate: int, al_seed: int) -> None:
    torch.set_num_threads(4)
    rows = []
    for schedule, loader in (
        ("epoch4", lambda: load_replicate(root, dataset, replicate)[1:4]),
        ("epoch40", lambda: load_sensitivity(root, dataset, replicate)[1:4]),
    ):
        identity, pool_features, pool_labels = loader()
        rows.extend(diversity_for_bundle(root, dataset, replicate, al_seed, schedule, identity, pool_features, pool_labels))
    path = root / sensitivity_trajectory_dir(dataset, replicate) / f"diversity_seed{al_seed}.json"
    write_json(
        path,
        {
            "dataset": dataset,
            "replicate": int(replicate),
            "al_seed": int(al_seed),
            "labels": list(DIVERSITY_LABELS),
            "hamming_member_cap": HAMMING_MEMBER_CAP,
            "rows": rows,
        },
    )


def geometry_states(dataset: str, replicate: int, schedule: str, identity, pool_features, pool_labels) -> list[dict]:
    states = []
    for seed in STABILITY_SEEDS:
        nested = nested_label_positions(pool_labels, list(GEOMETRY_LABELS), seed=seed)
        for size in GEOMETRY_LABELS:
            labeled = nested[size]
            for kind in HEADS:
                fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
                if kind == "dense":
                    eigenvalues, eigenvectors = torch.linalg.eigh(fit.gram)
                    inverse = torch.linalg.inv(fit.system())
                    dimension = fit.dimension
                else:
                    gram = fit.hessian / 2.0 - fit.lam * torch.eye(fit.hessian.shape[0], dtype=torch.float64)
                    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
                    inverse = 2.0 * torch.linalg.inv(fit.hessian)
                    dimension = int(fit.weights.numel())
                energy = perturbation_energy(eigenvalues, eigenvectors, pool_features, fit.lam)
                variances = {}
                for epsilon in EPSILONS:
                    variance = predictive_score_variance(pool_features, inverse, epsilon, fit.objective, dimension)
                    variances[f"{epsilon:.2f}"] = {"mean": float(variance.mean()), "max": float(variance.max())}
                check = None
                if kind == "dense" and seed == STABILITY_SEEDS[0] and size == 40:
                    rng = stream(dataset, "sensitivity-geometry-check", schedule, replicate, seed, size)
                    weights, _committee = draw_committee(
                        "dense", fit, pool_features[labeled], pool_labels[labeled], 0.10, None, 512, rng
                    )
                    delta = weights - fit.weights
                    formula = predictive_score_variance(pool_features, inverse, 0.10, fit.objective, dimension)
                    empirical = []
                    for class_index in range(CLASSES):
                        shifts = torch.einsum("mp,np->mn", delta[:, :, class_index], pool_features)
                        empirical.append(shifts.var(dim=0, unbiased=False))
                    empirical = torch.stack(empirical).mean(dim=0)
                    ratio = float((empirical.mean() / formula.mean()).item())
                    check = {"empirical_over_formula": ratio, "members": 512, "epsilon": 0.10}
                    if abs(ratio - 1.0) > 0.2:
                        raise RuntimeError(f"score-variance formula ratio is {ratio} for {dataset} {schedule}")
                    del weights
                states.append(
                    {
                        "seed": int(seed),
                        "labels": int(size),
                        "head": kind,
                        "objective": float(fit.objective),
                        "dimension": int(dimension),
                        "energy": energy,
                        "score_variance": variances,
                        "variance_check": check,
                    }
                )
        print(f"geometry {schedule} {dataset} r{replicate} seed {seed}", flush=True)
    return states


def run_geometry(root: Path, dataset: str, replicate: int) -> None:
    torch.set_num_threads(4)
    destination = root / sensitivity_trajectory_dir(dataset, replicate)
    for schedule, loader in (
        ("epoch4", lambda: load_replicate(root, dataset, replicate)[1:4]),
        ("epoch40", lambda: load_sensitivity(root, dataset, replicate)[1:4]),
    ):
        path = destination / f"geometry_{schedule}.json"
        if path.is_file():
            print(f"keep {path}", flush=True)
            continue
        identity, pool_features, pool_labels = loader()
        payload = {
            "dataset": dataset,
            "replicate": int(replicate),
            "schedule": schedule,
            "seeds": list(STABILITY_SEEDS),
            "label_draw": "nested uniform positions from the stability seeds, shared by the two schedules",
            "states": geometry_states(dataset, replicate, schedule, identity, pool_features, pool_labels),
        }
        assert_writable(str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(json_ready(payload)))
        temporary.replace(path)
        print(f"wrote {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("seed", "diversity", "geometry"), required=True)
    parser.add_argument("--dataset", choices=SENSITIVITY_DATASETS)
    parser.add_argument("--replicate", type=int)
    parser.add_argument("--al-seed", type=int)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    root = Path(args.root)
    if args.task is not None:
        dataset, replicate, al_seed = sensitivity_al_task(args.task)
    else:
        if args.dataset is None or args.replicate is None:
            raise SystemExit("a dataset and replicate are required")
        dataset, replicate, al_seed = args.dataset, args.replicate, args.al_seed
    if args.mode == "seed":
        if al_seed is None:
            raise SystemExit("seed mode requires an active-learning seed")
        run_seed(root, dataset, replicate, al_seed)
        return
    if args.mode == "diversity":
        if al_seed is None:
            raise SystemExit("diversity mode requires an active-learning seed")
        run_diversity(root, dataset, replicate, al_seed)
        return
    run_geometry(root, dataset, replicate)


if __name__ == "__main__":
    main()
