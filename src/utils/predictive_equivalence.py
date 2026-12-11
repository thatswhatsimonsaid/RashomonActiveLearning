"""Predictive signatures, exact deduplication, and complete-linkage weights.

A signature is the vector of hard class predictions on a finite reference set.
Distance is normalized Hamming distance on that set. Nothing in this module
reads labels, parameters, or a test split.

δ = 0 groups identical signatures. A positive δ runs complete-linkage
hierarchical clustering on the lexicographically sorted unique signatures and
cuts the tree at the largest integer disagreement count whose normalized
distance is at most δ. Copies of a signature inherit that signature's cluster.
The cut guarantees that every pair inside a cluster disagrees on at most
δ of the reference set. When several diameter-feasible partitions exist,
the scipy complete-linkage order on the sorted signatures is the canonical one.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import entropy, spearmanr

CLASSES = 10


def _as_predictions(predictions: np.ndarray) -> np.ndarray:
    array = np.asarray(predictions)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("predictions must have shape (members, reference points)")
    if not np.issubdtype(array.dtype, np.integer):
        if not np.allclose(array, np.rint(array)):
            raise ValueError("predictions must be integer class labels")
        array = np.rint(array)
    return np.ascontiguousarray(array, dtype=np.int16)


def unique_signatures(predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lexicographic unique rows.

    Returns the inverse index of each member, the sorted unique signatures,
    and the multiplicity of each signature.
    """
    array = _as_predictions(predictions)
    signatures, inverse, counts = np.unique(array, axis=0, return_inverse=True, return_counts=True)
    return inverse.astype(np.int32), signatures, counts.astype(np.int64)


def disagreement_counts(signatures: np.ndarray) -> np.ndarray:
    """Condensed integer Hamming counts between unique signatures."""
    if signatures.shape[0] < 2:
        return np.zeros(0, dtype=np.float64)
    proportion = pdist(np.asarray(signatures, dtype=np.float64), metric="hamming")
    return np.rint(proportion * signatures.shape[1]).astype(np.float64)


def allowed_disagreements(delta: float, width: int) -> int:
    """Largest disagreement count whose normalized Hamming distance is <= δ."""
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    return int(np.floor(float(delta) * int(width) + 1e-8))


def cluster_labels(predictions: np.ndarray, delta: float) -> np.ndarray:
    """Cluster ids, shape (members,), canonical and deterministic."""
    return cluster_at_deltas(predictions, (float(delta),))[float(delta)]


def cluster_at_deltas(predictions: np.ndarray, deltas: tuple[float, ...]) -> dict[float, np.ndarray]:
    """One linkage tree, cut at every δ. Keys are the requested floats."""
    if any(delta < 0 for delta in deltas):
        raise ValueError("delta must be nonnegative")
    inverse, signatures, _counts = unique_signatures(predictions)
    condensed = disagreement_counts(signatures) if signatures.shape[0] > 1 else np.zeros(0)
    cuts = _cuts(inverse, signatures.shape[1], condensed, deltas)
    return cuts


def _cuts(inverse: np.ndarray, width: int, condensed: np.ndarray, deltas: tuple[float, ...]) -> dict[float, np.ndarray]:
    if inverse.max(initial=0) == 0 and np.unique(inverse).size == 1:
        singleton = np.zeros(inverse.shape[0], dtype=np.int32)
        return {float(delta): singleton.copy() for delta in deltas}
    tree = linkage(condensed, method="complete")
    cuts = {}
    for delta in deltas:
        allowed = allowed_disagreements(delta, width)
        flat = fcluster(tree, t=float(allowed), criterion="distance").astype(np.int32)
        cuts[float(delta)] = _renumber(flat[inverse])
    return cuts


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Ids 0..K-1 ordered by the smallest member index in each cluster."""
    present = np.unique(labels)
    first = np.array([int(np.flatnonzero(labels == cluster)[0]) for cluster in present], dtype=int)
    remapped = np.empty(int(present.max()) + 1, dtype=np.int32)
    for new_id, old_position in enumerate(np.argsort(first, kind="mergesort")):
        remapped[int(present[old_position])] = new_id
    return remapped[labels]


def cluster_weights(labels: np.ndarray) -> np.ndarray:
    """Equal total weight per cluster, equal weight per member inside a cluster."""
    labels = np.asarray(labels, dtype=np.int32)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be one nonempty cluster id per member")
    _present, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = (1.0 / _present.size) / counts[inverse]
    return weights.astype(np.float64)


def cluster_weight_total_variation(labels: np.ndarray) -> float:
    """Total variation between model-frequency and equal-cluster masses.

    Q puts mass |G_k| / M on cluster k. Q_δ puts mass 1/K on each cluster.
    TV(Q, Q_δ) = 0.5 Σ_k | |G_k| / M − 1/K |. Equal sizes, a single cluster,
    and all singletons each give TV 0.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be one nonempty cluster id per member")
    counts = np.unique(labels, return_counts=True)[1].astype(np.float64)
    frequency = counts / counts.sum()
    equal = np.full(counts.size, 1.0 / counts.size)
    return float(0.5 * np.abs(frequency - equal).sum())


def copy_generator(rng: np.random.Generator) -> np.random.Generator:
    """A generator at the same state. Drawing from it does not move ``rng``."""
    import copy

    fork = np.random.default_rng()
    fork.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    return fork


def uniform_weights(members: int) -> np.ndarray:
    if members <= 0:
        raise ValueError("a committee needs at least one member")
    return np.full(members, 1.0 / members, dtype=np.float64)


def vote_probabilities(predictions: np.ndarray, weights: np.ndarray, n_classes: int = CLASSES) -> np.ndarray:
    """Weighted class proportions, shape (candidates, classes)."""
    array = _as_predictions(predictions)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (array.shape[0],):
        raise ValueError("weights must have one entry per committee member")
    if np.any(array < 0) or np.any(array >= n_classes):
        raise ValueError("a prediction is outside the class range")
    probabilities = np.zeros((array.shape[1], n_classes), dtype=np.float64)
    for class_index in range(n_classes):
        mask = array == class_index
        probabilities[:, class_index] = weights @ mask
    return probabilities


def vote_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats, matching ``scipy.stats.entropy`` on vote shares."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return entropy(probabilities.T)


def independent_disagreement(probabilities: np.ndarray) -> np.ndarray:
    """1 - Σ_c p_c(x)^2. This is an independent-draw disagreement, not a finite-pair rate."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return 1.0 - np.sum(probabilities * probabilities, axis=1)


def finite_pair_disagreement(predictions: np.ndarray) -> np.ndarray:
    """Mean indicator that two distinct members disagree, one value per candidate."""
    array = _as_predictions(predictions)
    members = array.shape[0]
    if members < 2:
        return np.zeros(array.shape[1], dtype=np.float64)
    total_pairs = members * (members - 1) / 2.0
    agreements = np.zeros(array.shape[1], dtype=np.float64)
    for class_index in np.unique(array):
        counts = np.sum(array == class_index, axis=0)
        agreements += counts * (counts - 1) / 2.0
    return 1.0 - agreements / total_pairs


def redundancy_summary(predictions: np.ndarray, deltas: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05)) -> dict:
    """Signature and cluster summaries. Pairwise quantiles include duplicate pairs."""
    inverse, signatures, counts = unique_signatures(predictions)
    members = int(inverse.shape[0])
    frequencies = counts / members
    condensed = disagreement_counts(signatures)
    histogram = _pair_histogram(counts, condensed, signatures.shape[1])
    quantiles = _histogram_quantiles(histogram, (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0))
    label_sets = _cuts(inverse, signatures.shape[1], condensed, tuple(deltas))
    clusters = {}
    for delta in deltas:
        labels = label_sets[float(delta)]
        weights = cluster_weights(labels)
        _ids, cluster_counts = np.unique(labels, return_counts=True)
        mass = cluster_counts / members
        clusters[f"{delta:.3f}"] = {
            "delta": float(delta),
            "clusters": int(cluster_counts.size),
            "max_cluster_size": int(cluster_counts.max()),
            "min_cluster_size": int(cluster_counts.min()),
            "median_cluster_size": float(np.median(cluster_counts)),
            "effective_clusters_under_model_weight": float(1.0 / np.sum(mass * mass)),
            "max_within_cluster_disagreements": int(_max_within_disagreements(signatures, inverse, labels)),
            "max_within_cluster_hamming": float(
                _max_within_disagreements(signatures, inverse, labels) / signatures.shape[1]
            ),
            "weight_sum": float(weights.sum()),
        }
    return {
        "members": members,
        "reference_size": int(signatures.shape[1]),
        "unique_signatures": int(signatures.shape[0]),
        "unique_ratio": float(signatures.shape[0] / members),
        "redundant_fraction": float(1.0 - signatures.shape[0] / members),
        "max_signature_frequency": float(frequencies.max()),
        "effective_signatures": float(1.0 / np.sum(frequencies * frequencies)),
        "multiplicity_min": int(counts.min()),
        "multiplicity_median": float(np.median(counts)),
        "multiplicity_max": int(counts.max()),
        "pairwise_hamming_quantiles": quantiles,
        "pairwise_zero_fraction": float(histogram[0] / histogram.sum()) if histogram.sum() else 1.0,
        "clusters": clusters,
    }


def _pair_histogram(counts: np.ndarray, condensed: np.ndarray, width: int) -> np.ndarray:
    histogram = np.zeros(width + 1, dtype=np.int64)
    histogram[0] = int(np.sum(counts * (counts - 1) // 2))
    condensed = np.asarray(condensed, dtype=np.int64)
    cursor = 0
    unique_count = counts.shape[0]
    for left in range(unique_count - 1):
        span = unique_count - left - 1
        distances = condensed[cursor : cursor + span]
        np.add.at(histogram, distances, counts[left] * counts[left + 1 :])
        cursor += span
    return histogram


def _histogram_quantiles(histogram: np.ndarray, probs: tuple[float, ...]) -> dict:
    total = int(histogram.sum())
    occupied = np.flatnonzero(histogram)
    if total == 0 or occupied.size == 0:
        return {f"{prob:.2f}": 0.0 for prob in probs}
    cumulative = np.cumsum(histogram)
    width = histogram.size - 1
    values = {}
    for prob in probs:
        if prob <= 0:
            count = int(occupied[0])
        elif prob >= 1:
            count = int(np.flatnonzero(histogram)[-1])
        else:
            target = prob * (total - 1)
            count = int(np.searchsorted(cumulative, target, side="left"))
        values[f"{prob:.2f}"] = float(count / width)
    return values


def _max_within_disagreements(signatures: np.ndarray, inverse: np.ndarray, labels: np.ndarray) -> int:
    maximum = 0
    for cluster in np.unique(labels):
        rows = np.unique(inverse[labels == cluster])
        if rows.size < 2:
            continue
        condensed = disagreement_counts(signatures[rows])
        if condensed.size:
            maximum = max(maximum, int(condensed.max()))
    return maximum


def score_weighting(predictions: np.ndarray, weights: np.ndarray, n_classes: int = CLASSES) -> dict:
    probabilities = vote_probabilities(predictions, weights, n_classes)
    scores = vote_entropy(probabilities)
    top = float(np.max(scores)) if scores.size else 0.0
    tied = np.flatnonzero(np.abs(scores - top) <= 1e-12) if scores.size else np.zeros(0, dtype=int)
    return {
        "scores": scores,
        "probabilities": probabilities,
        "mean_entropy": float(np.mean(scores)) if scores.size else 0.0,
        "mean_independent_disagreement": float(np.mean(independent_disagreement(probabilities))) if scores.size else 0.0,
        "tie_count": int(tied.size),
        "tied_positions": tied.astype(int),
        "deterministic_choice": int(tied[0]) if tied.size else None,
    }


def compare_scores(baseline: np.ndarray, alternative: np.ndarray, top_k: int = 10) -> dict:
    baseline = np.asarray(baseline, dtype=np.float64)
    alternative = np.asarray(alternative, dtype=np.float64)
    if baseline.shape != alternative.shape or baseline.ndim != 1:
        raise ValueError("score vectors must share one shape")
    base_tie = _tied(baseline)
    alt_tie = _tied(alternative)
    if baseline.size < 2 or np.unique(np.round(baseline, 12)).size < 2 or np.unique(np.round(alternative, 12)).size < 2:
        rank = None
    else:
        rank = float(spearmanr(baseline, alternative).statistic)
    k = min(int(top_k), baseline.size)
    base_top = set(np.argsort(-baseline, kind="mergesort")[:k].tolist())
    alt_top = set(np.argsort(-alternative, kind="mergesort")[:k].tolist())
    return {
        "spearman": rank,
        "top_k": k,
        "top_k_overlap": float(len(base_top & alt_top) / k) if k else None,
        "query_set_changed": bool(set(base_tie.tolist()) != set(alt_tie.tolist())),
        "mean_absolute_entropy_change": float(np.mean(np.abs(alternative - baseline))),
        "median_absolute_entropy_change": float(np.median(np.abs(alternative - baseline))),
        "p95_absolute_entropy_change": float(np.quantile(np.abs(alternative - baseline), 0.95)),
        "fraction_scores_changed": float(np.mean(np.abs(alternative - baseline) > 1e-8)),
    }


def _tied(scores: np.ndarray) -> np.ndarray:
    top = float(np.max(scores))
    return np.flatnonzero(np.abs(scores - top) <= 1e-12)
