"""Active learning on checkpoints chosen by validation accuracy.

Trajectories are written under the checkpoint-selection directory. The
40-epoch trajectories from the inherited last-only rule are read as the
paired control and are not rewritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.checkpoint_selection import (
    AL_SEEDS,
    HEADS,
    METHODS,
    SCHEDULE_TAG,
    SELECTION_RULE,
    active_learning_task,
    changed_cells,
    checkpoint_bundle_path,
    checkpoint_trajectory_dir,
)
from experiments.continuous_unreal.common import nested_label_positions
from experiments.continuous_unreal.replication_plan import (
    BOOTSTRAP_COMMITTEE,
    DENSE_COMMITTEE,
    FINAL_LABELS,
    INITIAL_LABELS,
    PRETRAINING,
    QUERY_COUNT,
    assert_writable,
    initial_seed,
    stream_seed,
)
from experiments.continuous_unreal.run_quadratic_replication import run_arm, write_json
from experiments.continuous_unreal.run_quadratic_trajectories import draw_committee, fit_head
from experiments.continuous_unreal.run_schedule_sensitivity import (
    METHOD_SPEC,
    committee_size,
    labeled_at,
    locked_initial,
    snapshot,
)
from experiments.continuous_unreal.schedule_sensitivity import (
    DIVERSITY_LABELS,
    HAMMING_MEMBER_CAP,
    sensitivity_trajectory_dir,
)


def load_checkpoint_bundle(root: Path, dataset: str, replicate: int):
    path = root / checkpoint_bundle_path(dataset, replicate)
    if not path.is_file():
        raise FileNotFoundError(f"missing validation-selected bundle {path}")
    bundle = torch.load(path, map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    pool_features = bundle["pool_features"].to(dtype=torch.float64)
    test_features = bundle["test_features"].to(dtype=torch.float64)
    pool_labels = bundle["pool_labels"].detach().cpu().numpy().astype(int)
    test_labels = bundle["test_labels"].detach().cpu().numpy().astype(int)
    if pool_features.shape[0] != 1000 or test_features.shape != (test_labels.shape[0], pool_features.shape[1]):
        raise RuntimeError(f"unexpected bundle shapes for {dataset} replicate {replicate}")
    if not str(bundle.get("comparison", "")).startswith("exploratory"):
        raise RuntimeError(f"{path} is not tagged as the checkpoint-selection bundle")
    return identity, pool_features, pool_labels, test_features, test_labels


def run_seed(root: Path, dataset: str, replicate: int, al_seed: int) -> None:
    torch.set_num_threads(4)
    if (dataset, int(replicate)) not in changed_cells() or al_seed not in AL_SEEDS:
        raise SystemExit("this runner only covers representations whose selected file changed")
    identity, pool_features, pool_labels, test_features, test_labels = load_checkpoint_bundle(root, dataset, replicate)
    initial = nested_label_positions(
        pool_labels,
        [INITIAL_LABELS],
        seed=initial_seed(dataset, replicate, al_seed),
    )[INITIAL_LABELS]
    control = locked_initial(root, dataset, replicate, al_seed)
    if [int(index) for index in initial] != control:
        raise RuntimeError("the initial labeled set does not match the locked trajectory")
    destination = root / checkpoint_trajectory_dir(dataset, replicate)
    inherited_dir = root / sensitivity_trajectory_dir(dataset, replicate)
    if destination.resolve() == inherited_dir.resolve():
        raise SystemExit("refusing to write checkpoint-selection trajectories over the 40-epoch trajectories")
    assert_writable(str(destination))
    for method in METHODS:
        epsilon, anchored = METHOD_SPEC[method]
        for kind in HEADS:
            path = destination / f"seed{al_seed}_{kind}_{method}.json"
            if path.is_file():
                payload = json.loads(path.read_text())
                if int(payload.get("query_count", -1)) == QUERY_COUNT and payload.get("schedule") == SCHEDULE_TAG:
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
            payload["schedule"] = SCHEDULE_TAG
            payload["checkpoint_rule"] = SELECTION_RULE
            payload["paired_control"] = (
                "40-epoch trajectory selected by the last-only rule, same split, seed, and initial labels"
            )
            payload["exploratory"] = True
            payload["pretraining"] = PRETRAINING[dataset]
            payload["final_labels"] = FINAL_LABELS
            payload["selection_used_active_learning"] = False
            payload["selection_used_official_test"] = False
            write_json(path, payload)
    print("CHECKPOINT_SEED_DONE", dataset, replicate, al_seed, flush=True)


def run_diversity(root: Path, dataset: str, replicate: int, al_seed: int) -> None:
    torch.set_num_threads(4)
    identity, pool_features, pool_labels, _test_features, _test_labels = load_checkpoint_bundle(root, dataset, replicate)
    directory = root / checkpoint_trajectory_dir(dataset, replicate)
    rows = []
    for method in ("ordinary_bootstrap", "quadratic_eps0.10"):
        epsilon, anchored = METHOD_SPEC[method]
        for kind in HEADS:
            payload = json.loads((directory / f"seed{al_seed}_{kind}_{method}.json").read_text())
            if payload.get("schedule") != SCHEDULE_TAG:
                raise RuntimeError(f"diversity source is not a {SCHEDULE_TAG} trajectory")
            for budget in DIVERSITY_LABELS:
                labeled = labeled_at(payload, budget)
                fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
                rng = np.random.default_rng(
                    stream_seed(
                        "checkpoint-selection-diversity",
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
                        "schedule": SCHEDULE_TAG,
                        "head": kind,
                        "method": method,
                        "labels": int(budget),
                        "objective": float(fit.objective),
                        "draw": "fresh committee at this checkpoint's labeled set; not a replay of the acquisition RNG",
                        **measured,
                    }
                )
                del weights
                print(
                    f"diversity {dataset} r{replicate} s{al_seed} {kind} {method} labels {budget} "
                    f"hamming {measured['median_pairwise_hamming']:.4f}",
                    flush=True,
                )
    path = directory / f"diversity_seed{al_seed}.json"
    write_json(
        path,
        {
            "dataset": dataset,
            "replicate": int(replicate),
            "al_seed": int(al_seed),
            "schedule": SCHEDULE_TAG,
            "labels": list(DIVERSITY_LABELS),
            "hamming_member_cap": HAMMING_MEMBER_CAP,
            "rows": rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mode", choices=("seed", "diversity"), required=True)
    parser.add_argument("--task", type=int, required=True)
    args = parser.parse_args()
    dataset, replicate, al_seed = active_learning_task(args.task)
    if args.mode == "seed":
        run_seed(Path(args.root), dataset, replicate, al_seed)
    else:
        run_diversity(Path(args.root), dataset, replicate, al_seed)


if __name__ == "__main__":
    main()
