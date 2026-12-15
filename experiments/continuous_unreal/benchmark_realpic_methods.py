"""Time the added acquisition rules and check that a resumed draw matches a fresh one.

The script loads one locked bundle and fits the quadratic head on a fixed
prefix of the pool. It does not read the official test labels, does not write
under a locked result directory, and does not choose a committee size from
the scores it prints. Spearman values are diagnostics of acquisition scores.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments.continuous_unreal.realpic_acquire import log_volume, time_acquisition
from experiments.continuous_unreal.realpic_expansion_plan import (
    DENSE_COMMITTEE,
    MASKED_COMMITTEE,
    PRIMARY_EPSILON,
    assert_expansion_path,
)
from experiments.continuous_unreal.run_quadratic_replication import load_replicate
from experiments.continuous_unreal.run_quadratic_trajectories import fit_head, unlabeled_positions

METHODS = ("quadratic_unreal", "gaussian_qbc", "gaussian_head_bald", "rashomon_bald", "breal", "coreset")
BUDGETS = (40, 200, 500)
SPEARMAN_SIZES = {
    "masked": (256, 512, 1024),
    "dense": (1024, 4096, 8192),
}
SPEARMAN_METHODS = ("gaussian_qbc", "gaussian_head_bald", "rashomon_bald", "breal", "quadratic_unreal")


def _fit_at(kind, pool_features, pool_labels, identity, budget: int):
    import time

    labeled = np.arange(budget, dtype=int)
    unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
    t0 = time.perf_counter()
    fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
    return fit, labeled, unlabeled, time.perf_counter() - t0


def _stream(method: str, kind: str, budget: int, size: int) -> np.random.Generator:
    text = f"realpic-probe-v1:{method}:{kind}:{budget}:{size}"
    digest = hashlib.sha256(text.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def run_timing(root: Path) -> list[dict]:
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, "cifar10", 0)
    rows = []
    for kind in ("masked", "dense"):
        size = MASKED_COMMITTEE if kind == "masked" else DENSE_COMMITTEE
        for budget in BUDGETS:
            fit, labeled, unlabeled, fit_seconds = _fit_at(kind, pool_features, pool_labels, identity, budget)
            volume = float(log_volume(kind, fit, PRIMARY_EPSILON))
            for method in METHODS:
                measured = time_acquisition(
                    kind,
                    method,
                    fit,
                    identity,
                    pool_features[labeled],
                    pool_features[unlabeled],
                    labeled,
                    pool_features,
                    _stream(method, kind, budget, size),
                    size,
                )
                measured.pop("scores")
                measured["fit_seconds"] = fit_seconds
                measured["log_volume"] = volume
                measured["budget"] = int(budget)
                measured["committee_size"] = int(size if method != "coreset" else 0)
                rows.append(measured)
                print(
                    "TIMING "
                    + json.dumps({key: measured[key] for key in ("method", "head", "budget", "fit_seconds", "draw_seconds", "score_seconds")}),
                    flush=True,
                )
    return rows


def run_spearman(root: Path) -> list[dict]:
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, "cifar10", 0)
    rows = []
    for kind in ("masked", "dense"):
        sizes = SPEARMAN_SIZES[kind]
        reference = sizes[-1]
        for budget in (40, 200):
            fit, labeled, unlabeled, _fit_seconds = _fit_at(kind, pool_features, pool_labels, identity, budget)
            for method in SPEARMAN_METHODS:
                reference_scores = time_acquisition(
                    kind,
                    method,
                    fit,
                    identity,
                    pool_features[labeled],
                    pool_features[unlabeled],
                    labeled,
                    pool_features,
                    _stream(method, kind, budget, reference),
                    reference,
                )["scores"]
                for size in sizes[:-1]:
                    scores = time_acquisition(
                        kind,
                        method,
                        fit,
                        identity,
                        pool_features[labeled],
                        pool_features[unlabeled],
                        labeled,
                        pool_features,
                        _stream(method, kind, budget, size),
                        size,
                    )["scores"]
                    rho = float(spearmanr(reference_scores, scores).statistic)
                    row = {
                        "method": method,
                        "head": kind,
                        "budget": int(budget),
                        "size": int(size),
                        "reference_size": int(reference),
                        "spearman": rho,
                    }
                    rows.append(row)
                    print("SPEARMAN " + json.dumps(row), flush=True)
    return rows


def _advance(kind, method, pool_features, pool_labels, identity, labeled: list[int], rng, steps: int) -> list[int]:
    from experiments.continuous_unreal.realpic_expansion_plan import committee_size

    chosen = []
    size = committee_size(kind)
    for _step in range(steps):
        labeled_index = np.asarray(labeled, dtype=int)
        fit = fit_head(kind, pool_features[labeled_index], pool_labels[labeled_index], identity)
        unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
        measured = time_acquisition(
            kind,
            method,
            fit,
            identity,
            pool_features[labeled_index],
            pool_features[unlabeled],
            labeled_index,
            pool_features,
            rng,
            size,
        )
        selected = int(unlabeled[measured["choice"]])
        chosen.append(selected)
        labeled.append(selected)
    return chosen


def run_resume_check(root: Path) -> list[dict]:
    """Continuing a generator from its saved state must reproduce the fresh suffix."""
    _bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, "cifar10", 0)
    rows = []
    for kind, steps, resume_at in (("masked", 4, 2), ("dense", 2, 1)):
        for method in ("gaussian_qbc", "gaussian_head_bald", "rashomon_bald", "breal", "coreset"):
            fresh_rng = np.random.default_rng(17)
            fresh = _advance(kind, method, pool_features, pool_labels, identity, list(range(40)), fresh_rng, steps)
            prefix_rng = np.random.default_rng(17)
            prefix_labeled = list(range(40))
            prefix = _advance(kind, method, pool_features, pool_labels, identity, prefix_labeled, prefix_rng, resume_at)
            saved_state = copy.deepcopy(prefix_rng.bit_generator.state)
            restored = np.random.default_rng(0)
            restored.bit_generator.state = saved_state
            suffix = _advance(
                kind,
                method,
                pool_features,
                pool_labels,
                identity,
                list(prefix_labeled),
                restored,
                steps - resume_at,
            )
            matched = prefix + suffix == fresh
            row = {
                "method": method,
                "head": kind,
                "steps": steps,
                "resume_at": resume_at,
                "suffix_matches_fresh": matched,
            }
            rows.append(row)
            print("RESUME " + json.dumps(row), flush=True)
            if not matched:
                raise RuntimeError(f"resume check diverged for {kind} {method}")
    return rows


def main() -> None:
    root = Path("/homes/simondn/VREAL")
    destination = root / "logs" / "realpic_method_probe.json"
    assert_expansion_path(str(root / "results" / "study_vision_continuous" / "realpic_expansion" / "probe.json"))
    torch.set_num_threads(4)
    payload = {
        "timing": run_timing(root),
        "spearman": run_spearman(root),
        "resume": run_resume_check(root),
    }
    destination.write_text(json.dumps(payload))
    print(f"PROBE_OK {destination}", flush=True)


if __name__ == "__main__":
    main()
