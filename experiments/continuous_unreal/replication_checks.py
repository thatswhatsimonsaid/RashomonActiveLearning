"""Correctness checks that do not depend on a finished trajectory.

Bootstrap counts are compared with an independent loop that follows the
vectorized generator order. Committee membership uses the same ellipsoid
tolerances as the frozen quadratic study. Ranking stability is recorded and
does not change the committee size.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.continuous_unreal.replication_plan import (
    DENSE_COMMITTEE,
    IDENTITY_TOLERANCE,
    MASKED_COMMITTEE,
    QUAD_TOLERANCE,
)
from experiments.continuous_unreal.run_quadratic_trajectories import (
    committee_scores,
    draw_committee,
    fit_head,
    safe_spearman,
)
from src.utils.quadratic_acquire import vectorized_bootstrap_counts
from src.utils.quadratic_dense import dense_weights_from_multiplicities, fit_dense_quadratic
from src.utils.quadratic_head import fit_quadratic, quadratic_weights, weights_from_multiplicities


def reference_vectorized_counts(labels: np.ndarray, count: int, rng: np.random.Generator, anchored: bool) -> np.ndarray:
    """Python loop over the same generator calls as ``vectorized_bootstrap_counts``."""
    labels = np.asarray(labels)
    population = int(labels.shape[0])
    counts = np.zeros((count, population), dtype=np.float64)
    if anchored:
        for class_index in np.unique(labels):
            members = np.flatnonzero(labels == class_index)
            picks = rng.choice(members, size=count, replace=True)
            for row, pick in enumerate(picks):
                counts[row, int(pick)] += 1.0
    draws = rng.choice(population, size=(count, population), replace=True)
    for row in range(count):
        for draw in draws[row]:
            counts[row, int(draw)] += 1.0
    return counts


def assert_bootstrap_counts(labels: np.ndarray, count: int = 12, seed: int = 11) -> None:
    for anchored in (False, True):
        left = vectorized_bootstrap_counts(labels, count, np.random.default_rng(seed), anchored)
        right = reference_vectorized_counts(labels, count, np.random.default_rng(seed), anchored)
        if not np.array_equal(left, right):
            raise RuntimeError(f"vectorized bootstrap counts drifted for anchored={anchored}")
        observed = len(np.unique(labels))
        expected = labels.shape[0] + (observed if anchored else 0)
        if not np.all(left.sum(axis=1) == expected):
            raise RuntimeError("bootstrap row totals do not match the sample length")
        if anchored:
            for row in left:
                present = {int(labels[index]) for index in np.flatnonzero(row > 0)}
                if present != set(int(value) for value in np.unique(labels)):
                    raise RuntimeError("anchored bootstrap omitted an observed class")


def assert_multiplicity_matches_refit(features: torch.Tensor, labels: torch.Tensor, identity: torch.Tensor) -> None:
    """One ordinary and one anchored multiplicity match an expanded-sample refit."""
    labels_np = labels.detach().cpu().numpy()
    for kind, anchored in (("masked", False), ("dense", True)):
        counts = vectorized_bootstrap_counts(labels_np, 1, np.random.default_rng(19 + anchored), anchored)[0]
        repeats = np.repeat(np.arange(labels_np.shape[0]), counts.astype(int))
        multiplicity = torch.tensor(counts)
        if kind == "masked":
            solved = weights_from_multiplicities(features, labels, identity, multiplicity)
            refit = quadratic_weights(features[repeats], labels[repeats], identity)
        else:
            solved = dense_weights_from_multiplicities(
                features, labels, multiplicity, int(identity.shape[1])
            )
            refit = fit_dense_quadratic(features[repeats], labels[repeats], int(identity.shape[1])).weights
        if not torch.allclose(solved, refit, atol=1e-8, rtol=1e-6):
            gap = float(torch.max(torch.abs(solved - refit)))
            raise RuntimeError(f"{kind} multiplicity solve does not match the expanded refit, gap {gap}")


def assert_committee_membership(features: torch.Tensor, labels: torch.Tensor, identity: torch.Tensor, count: int = 64) -> None:
    label_np = labels.detach().cpu().numpy()
    for kind in ("masked", "dense"):
        fit = fit_head(kind, features, label_np, identity)
        _weights, committee = draw_committee(
            kind,
            fit,
            features,
            label_np,
            0.10,
            None,
            count,
            np.random.default_rng(23 if kind == "masked" else 29),
        )
        if float(committee["quad_form"].max()) > 2.0 + QUAD_TOLERANCE:
            raise RuntimeError(f"{kind} committee left the ellipsoid")
        if float(committee["identity_error"]) > IDENTITY_TOLERANCE or not bool(torch.all(committee["inside_sublevel"])):
            raise RuntimeError(f"{kind} committee failed the objective identity")


def ranking_stability(
    kind: str,
    pool_features: torch.Tensor,
    pool_labels: np.ndarray,
    labeled: np.ndarray,
    identity: torch.Tensor,
    dataset: str,
    replicate: int,
) -> dict:
    """Two committees at the frozen size. A finite Spearman passes. The size stays put."""
    from experiments.continuous_unreal.replication_plan import stream_seed

    fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
    mask = np.ones(pool_features.shape[0], dtype=bool)
    mask[np.asarray(labeled, dtype=int)] = False
    unlabeled = pool_features[mask]
    size = MASKED_COMMITTEE if kind == "masked" else DENSE_COMMITTEE
    scored = []
    maxima = []
    for draw in (0, 1):
        weights, committee = draw_committee(
            kind,
            fit,
            pool_features[labeled],
            pool_labels[labeled],
            0.10,
            None,
            size,
            np.random.default_rng(stream_seed("stability", dataset, replicate, kind, draw)),
        )
        scores, _disagreement = committee_scores(kind, weights, identity, unlabeled)
        scored.append(scores)
        maxima.append(float(committee["quad_form"].max()))
        if maxima[-1] > 2.0 + QUAD_TOLERANCE or float(committee["identity_error"]) > IDENTITY_TOLERANCE:
            raise RuntimeError(f"{kind} stability committee failed membership")
        del weights
    spearman = safe_spearman(scored[0], scored[1])
    if spearman is None:
        raise RuntimeError(f"{kind} acquisition ranks have an undefined Spearman correlation")
    return {
        "head": kind,
        "committee_size": int(size),
        "spearman": float(spearman),
        "quad_form_max": maxima,
        "size_changed": False,
    }


def synthetic_quadratic_case(n: int = 36, width: int = 4, classes: int = 4, seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n, classes * width, generator=generator, dtype=torch.float64)
    identity = torch.zeros(classes * width, classes, dtype=torch.float64)
    for class_index in range(classes):
        identity[class_index * width : (class_index + 1) * width, class_index] = 1
    labels = torch.randint(0, classes, (n,), generator=generator)
    return features, labels, identity


def run_synthetic_checks() -> None:
    features, labels, identity = synthetic_quadratic_case()
    assert_bootstrap_counts(labels.numpy())
    assert_multiplicity_matches_refit(features, labels, identity)
    assert_committee_membership(features, labels, identity, count=32)
    fit = fit_quadratic(features, labels, identity)
    if not torch.isfinite(fit.weights).all():
        raise RuntimeError("synthetic masked fit is non-finite")
    print("REPLICATION_SYNTHETIC_CHECKS_OK", flush=True)
