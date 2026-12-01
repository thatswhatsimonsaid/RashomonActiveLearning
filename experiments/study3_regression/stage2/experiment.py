"""One-step acquisition on the four-atom regression problem.

UNREAL uses uniform variance over legal structures inside the epsilon
committee. Bootstrap QBC uses the exact multinomial law of the tie-broken
global penalized ERM. Passive querying is uniform on atoms that do not
appear in the initial sample. The scored predictor is always the tie-broken
optimum, never a committee average.
"""

from __future__ import annotations

import math
from math import lgamma
from functools import lru_cache

from experiments.study3_regression.stage2.trees import (
    ATOMS,
    enumerate_fitted,
    population_risk,
    predictive_variance,
    rashomon_committee,
    select_optimal,
)

EPSILONS = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.00)


def compositions(total, parts):
    """Nonnegative integer vectors of length `parts` that sum to `total`."""
    if parts == 1:
        yield (total,)
        return
    for count in range(total + 1):
        for rest in compositions(total - count, parts - 1):
            yield (count,) + rest


def multinomial_probability(counts, probabilities):
    total = sum(counts)
    log_probability = lgamma(total + 1)
    for count, probability in zip(counts, probabilities):
        log_probability -= lgamma(count + 1)
        if count:
            if probability <= 0:
                return 0.0
            log_probability += count * math.log(probability)
    return math.exp(log_probability)


def eligible_atoms(counts):
    """Unseen input atoms. Repeated rows of a seen atom are not eligible."""
    return [index for index, count in enumerate(counts) if int(count) == 0]


def _argmax(scores, candidates):
    """Largest score, then the smallest atom index."""
    best_score = max(scores[index] for index in candidates)
    tied = [index for index in candidates if abs(scores[index] - best_score) <= 1e-12]
    return min(tied), tied, best_score


class PersistentPermutation:
    """One shuffle of the candidate ids, then consumed without replacement."""

    def __init__(self, rng):
        self.rng = rng
        self._remaining = []

    def select(self, candidates):
        candidates = list(candidates)
        if not candidates:
            raise ValueError("no eligible candidate")
        if not self._remaining or any(item not in candidates for item in self._remaining):
            self._remaining = list(candidates)
            self.rng.shuffle(self._remaining)
        chosen = self._remaining.pop(0)
        if chosen not in candidates:
            raise RuntimeError("permutation left the eligible set")
        return chosen


def bootstrap_winner_law(counts, lam, max_depth):
    """Exact conditional law of the tie-broken bootstrap ERM.

    A bootstrap draw is a multinomial count of the observed atoms. Atoms
    absent from the initial sample have probability 0 and stay absent.
    """
    return _bootstrap_winner_law(tuple(int(count) for count in counts), float(lam), int(max_depth))


@lru_cache(maxsize=None)
def _bootstrap_winner_law(counts, lam, max_depth):
    total = sum(counts)
    if total <= 0:
        raise ValueError("empty sample")
    empirical = [count / total for count in counts]
    mass = {}
    tie_probability = 0.0
    for draw in compositions(total, 4):
        probability = multinomial_probability(draw, empirical)
        if probability <= 0:
            continue
        trees = enumerate_fitted(draw, lam, max_depth)
        if not trees:
            continue
        winner, tied = select_optimal(trees)
        if len(tied) > 1:
            tie_probability += probability
        mass[winner.signature] = mass.get(winner.signature, 0.0) + probability
    return mass, tie_probability


def _mixture_variance(mass, atom_index):
    mean = 0.0
    second = 0.0
    for signature, probability in mass.items():
        value = signature[atom_index]
        mean += probability * value
        second += probability * value * value
    return max(0.0, second - mean * mean)


def query_scores(counts, lam, max_depth, epsilon):
    trees = enumerate_fitted(counts, lam, max_depth)
    members, optimal, bound = rashomon_committee(trees, epsilon)
    eligible = eligible_atoms(counts)
    unreal = [predictive_variance(members, index) for index in range(4)]
    unique = [predictive_variance(members, index, unique_signatures=True) for index in range(4)]
    mass, tie_probability = bootstrap_winner_law(counts, lam, max_depth)
    bootstrap = [_mixture_variance(mass, index) for index in range(4)]
    return {
        "trees": trees,
        "members": members,
        "optimal": optimal,
        "bound": bound,
        "eligible": eligible,
        "unreal": unreal,
        "unique": unique,
        "bootstrap": bootstrap,
        "bootstrap_tie_probability": tie_probability,
        "n_signatures": len({tree.signature for tree in members}),
    }


def refit_risk(counts, query, lam, max_depth, probabilities):
    updated = list(counts)
    updated[query] += 1
    trees = enumerate_fitted(updated, lam, max_depth)
    optimal, tied = select_optimal(trees)
    risks = [population_risk(tree.prediction, probabilities) for tree in tied]
    return {
        "risk": population_risk(optimal.prediction, probabilities),
        "tied": len(tied),
        "risk_among_tied": risks,
        "prediction": list(optimal.prediction),
        "objective": optimal.objective,
        "structure_leaves": optimal.n_leaves,
    }


def evaluate_state(counts, lam, max_depth, epsilon, probabilities):
    """One initial count vector. Returns None when every atom was already seen."""
    state = query_scores(counts, lam, max_depth, epsilon)
    eligible = state["eligible"]
    if not eligible:
        return None
    pre_risk = population_risk(state["optimal"].prediction, probabilities)
    by_query = {
        index: refit_risk(counts, index, lam, max_depth, probabilities) for index in eligible
    }
    unreal_choice, unreal_ties, _score = _argmax(state["unreal"], eligible)
    unique_choice, _unique_ties, _unique_score = _argmax(state["unique"], eligible)
    bootstrap_choice, bootstrap_ties, _bootstrap_score = _argmax(state["bootstrap"], eligible)
    oracle_choice, oracle_ties, _oracle = _argmax(
        {index: -by_query[index]["risk"] for index in eligible},
        eligible,
    )
    passive_risk = sum(by_query[index]["risk"] for index in eligible) / len(eligible)
    return {
        "counts": list(counts),
        "eligible": eligible,
        "pre_risk": pre_risk,
        "optimal_objective": state["optimal"].objective,
        "committee_size": len(state["members"]),
        "unique_signatures": state["n_signatures"],
        "bound": state["bound"],
        "unreal_query": unreal_choice,
        "unreal_tie_count": len(unreal_ties),
        "unique_query": unique_choice,
        "bootstrap_query": bootstrap_choice,
        "bootstrap_tie_count": len(bootstrap_ties),
        "bootstrap_optimum_tie_probability": state["bootstrap_tie_probability"],
        "oracle_query": oracle_choice,
        "oracle_tie_count": len(oracle_ties),
        "unreal_risk": by_query[unreal_choice]["risk"],
        "bootstrap_risk": by_query[bootstrap_choice]["risk"],
        "passive_risk": passive_risk,
        "oracle_risk": by_query[oracle_choice]["risk"],
        "query_risk": {str(index): by_query[index]["risk"] for index in eligible},
        "variance_changes_query": unreal_choice != unique_choice,
        "risks_differ_inside_unreal_tie": len({round(by_query[index]["risk"], 10) for index in unreal_ties}) > 1,
    }


def average_states(n, lam, max_depth, epsilon, evaluation, sampling):
    """Unconditional one-step risk, weighted by the sampling design Q."""
    totals = {
        "probability": 0.0,
        "unreal": 0.0,
        "bootstrap": 0.0,
        "passive": 0.0,
        "oracle": 0.0,
        "pre": 0.0,
        "unreal_matches_oracle": 0.0,
        "bootstrap_matches_oracle": 0.0,
        "passive_can_match_oracle": 0.0,
        "committee_size": 0.0,
        "unique_signatures": 0.0,
        "no_query_probability": 0.0,
        "states": 0,
        "query_states": 0,
        "variance_changes_query": 0.0,
        "tie_risk_disagreement": 0.0,
    }
    examples = []
    for counts in compositions(n, 4):
        probability = multinomial_probability(counts, sampling)
        if probability <= 0:
            continue
        outcome = evaluate_state(counts, lam, max_depth, epsilon, evaluation)
        if outcome is None:
            totals["no_query_probability"] += probability
            continue
        totals["probability"] += probability
        totals["states"] += 1
        totals["query_states"] += 1
        for name, key in (
            ("unreal", "unreal_risk"),
            ("bootstrap", "bootstrap_risk"),
            ("passive", "passive_risk"),
            ("oracle", "oracle_risk"),
            ("pre", "pre_risk"),
        ):
            totals[name] += probability * outcome[key]
        totals["unreal_matches_oracle"] += probability * (outcome["unreal_query"] == outcome["oracle_query"])
        totals["bootstrap_matches_oracle"] += probability * (
            outcome["bootstrap_query"] == outcome["oracle_query"]
        )
        totals["passive_can_match_oracle"] += probability * (
            outcome["oracle_query"] in outcome["eligible"]
        )
        totals["committee_size"] += probability * outcome["committee_size"]
        totals["unique_signatures"] += probability * outcome["unique_signatures"]
        totals["variance_changes_query"] += probability * outcome["variance_changes_query"]
        totals["tie_risk_disagreement"] += probability * outcome["risks_differ_inside_unreal_tie"]
        if len(examples) < 8:
            examples.append({"probability": probability, **_public_outcome(outcome)})
    weight = totals["probability"]
    averaged = {}
    for key in (
        "unreal",
        "bootstrap",
        "passive",
        "oracle",
        "pre",
        "unreal_matches_oracle",
        "bootstrap_matches_oracle",
        "committee_size",
        "unique_signatures",
        "variance_changes_query",
        "tie_risk_disagreement",
    ):
        averaged[key] = None if weight <= 0 else totals[key] / weight
    averaged["query_probability"] = weight
    averaged["no_query_probability"] = totals["no_query_probability"]
    averaged["query_states"] = totals["query_states"]
    averaged["examples"] = examples
    return averaged


def _public_outcome(outcome):
    hidden = {"bound"}
    return {key: value for key, value in outcome.items() if key not in hidden}


def run_design(n, lam, max_depth, evaluation, sampling, epsilons=EPSILONS):
    rows = []
    for epsilon in epsilons:
        summary = average_states(n, lam, max_depth, epsilon, evaluation, sampling)
        summary["epsilon"] = epsilon
        summary["n"] = n
        summary["lambda"] = lam
        summary["max_depth"] = max_depth
        rows.append(summary)
    return rows
