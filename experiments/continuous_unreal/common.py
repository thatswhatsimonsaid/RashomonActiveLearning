"""Shared bundle, labeling, and scoring helpers for the continuous pilot."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr

from src.utils.acquisition import choose_maximum, class_predictions, vote_entropy
from src.utils.masked_head import CenterFit


def feature_matrix(bundle: dict, frame) -> torch.Tensor:
    rows = [bundle["similarity_cache"][int(image_id)] for image_id in frame["image_id"]]
    return torch.tensor(np.stack(rows), dtype=torch.float64)


def nested_label_positions(labels: np.ndarray, sizes: list[int], seed: int = 0) -> dict[int, np.ndarray]:
    """One nested uniform labeled set. This is not an acquisition trajectory."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    chosen = []
    for class_index in sorted(np.unique(labels).tolist()):
        chosen.append(int(rng.choice(np.flatnonzero(labels == class_index))))
    remaining = [index for index in range(len(labels)) if index not in set(chosen)]
    remaining = rng.permutation(np.asarray(remaining, dtype=int)).tolist()
    chosen.extend(int(index) for index in remaining)
    return {size: np.asarray(chosen[:size], dtype=int) for size in sizes}


def unlabeled_positions(pool_size: int, labeled: np.ndarray) -> np.ndarray:
    mask = np.ones(pool_size, dtype=bool)
    mask[labeled] = False
    return np.flatnonzero(mask)


def score_committee(
    fit: CenterFit,
    weights: torch.Tensor,
    features: torch.Tensor,
    tie_rng: np.random.Generator | None = None,
) -> dict:
    predictions = class_predictions(fit, weights, features)
    scores = vote_entropy(predictions, num_classes=10)
    if tie_rng is None:
        tie_rng = np.random.default_rng(0)
    choice, ties, margin = choose_maximum(scores, tie_rng)
    members = predictions.shape[1]
    disagreements = []
    for left in range(members):
        for right in range(left + 1, members):
            disagreements.append(float(np.mean(predictions[:, left] != predictions[:, right])))
    selected_votes = np.bincount(predictions[choice], minlength=10).tolist()
    return {
        "scores": scores,
        "predictions": predictions,
        "choice": int(choice),
        "ties": int(ties),
        "margin": float(margin),
        "mean_entropy": float(scores.mean()),
        "unanimous_fraction": float(np.mean(scores <= 1e-12)),
        "mean_pairwise_disagreement": float(np.mean(disagreements)) if disagreements else 0.0,
        "selected_votes": selected_votes,
        "negative_weight_fraction": float((weights < 0).double().mean()),
    }


def rank_agreement(left: np.ndarray, right: np.ndarray) -> dict:
    correlation = spearmanr(left, right).correlation
    left_choice, left_ties, _left_margin = choose_maximum(left, np.random.default_rng(0))
    right_choice, right_ties, _right_margin = choose_maximum(right, np.random.default_rng(0))
    return {
        "spearman": None if correlation is None or np.isnan(correlation) else float(correlation),
        "same_selection": bool(left_choice == right_choice),
        "left_ties": int(left_ties),
        "right_ties": int(right_ties),
    }


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number) or np.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value
