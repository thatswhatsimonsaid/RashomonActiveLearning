"""Shared acquisition rules for the continuous-UNREAL pilot.

Every method predicts with the same masked-head minimizer. Committee methods
differ only in the weights they score. Ties among equal scores are broken by
an advancing random generator, uniformly among the tied rows.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import entropy

from src.utils.masked_head import CenterFit, fit_center, logits


def class_predictions(fit: CenterFit, weights: torch.Tensor, features: torch.Tensor) -> np.ndarray:
    """Hard classes, shape (candidates, members)."""
    scores = logits(features.to(dtype=weights.dtype), weights, fit.identity)
    if scores.ndim == 2:
        return scores.argmax(dim=-1).detach().cpu().numpy()[:, None]
    return scores.argmax(dim=-1).detach().cpu().numpy().T


def vote_entropy(predictions: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Entropy of the uniform vote distribution. Missing classes stay in the simplex."""
    votes = np.zeros((predictions.shape[0], num_classes), dtype=float)
    labels = predictions.astype(int)
    for member in range(labels.shape[1]):
        votes[np.arange(labels.shape[0]), labels[:, member]] += 1.0
    votes /= votes.sum(axis=1, keepdims=True)
    return entropy(votes.T)


def choose_maximum(scores: np.ndarray, rng: np.random.Generator) -> tuple[int, int, float]:
    """Return the local row, the tie count, and the margin to the runner-up.

    The row is uniform among exact maxima. ``np.argmax`` is not used, so the
    earliest pool row has no priority.
    """
    top = float(np.max(scores))
    tied = np.flatnonzero(np.abs(scores - top) <= 1e-12)
    choice = int(rng.choice(tied))
    order = np.argsort(scores)
    runner_up = float(scores[order[-2]]) if scores.size > 1 else top
    return choice, int(tied.size), top - runner_up


def bootstrap_committee(
    features: torch.Tensor,
    labels: torch.Tensor,
    identity: torch.Tensor,
    count: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Refit the shared objective on bootstrap resamples of the labeled rows."""
    labels_np = labels.detach().cpu().numpy()
    members = []
    for _ in range(count):
        anchors = [int(rng.choice(np.flatnonzero(labels_np == label))) for label in np.unique(labels_np)]
        resampled = rng.choice(labels_np.shape[0], size=labels_np.shape[0], replace=True)
        sample = np.concatenate([np.asarray(anchors, dtype=int), resampled])
        fit = fit_center(features[sample], labels[sample], identity)
        members.append(fit.weights)
    return torch.stack(members)
