"""Exact one-step risks, tie sensitivity, and bootstrap variance parts.

The final predictor is always the tie-broken penalized ERM. Acquisition
ties are separate: the primary rule keeps the smallest atom index, and a
sensitivity analysis replaces that rule with a uniform draw on the tied
atoms for UNREAL and for bootstrap QBC.
"""

from __future__ import annotations

import math
from math import lgamma

from experiments.study3_regression.stage2.experiment import compositions
from experiments.study3_regression.stage2.objective import total_sum_of_squares
from experiments.study3_regression.stage3.enumerate import (
    fitted_geometry,
    penalized,
    select_geometry,
    structure_text,
)

TIE = 1e-12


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


def population_risk(prediction, response, probabilities):
    risk = 0.0
    for probability, predicted, truth in zip(probabilities, prediction, response):
        gap = float(predicted) - float(truth)
        risk += float(probability) * gap * gap
    return risk


def _support_mask(counts):
    mask = 0
    for index, count in enumerate(counts):
        if int(count) > 0:
            mask |= 1 << index
    return mask


def _eligible(counts):
    return [index for index, count in enumerate(counts) if int(count) == 0]


def _maximizers(scores, eligible):
    best = max(scores[index] for index in eligible)
    return [index for index in eligible if abs(scores[index] - best) <= TIE], best


def _variance(weighted_values):
    """Variance of a discrete law. weighted_values is (value, probability)."""
    total = 0.0
    mean = 0.0
    second = 0.0
    for value, probability in weighted_values:
        total += probability
        mean += probability * value
        second += probability * value * value
    if total <= 0:
        return 0.0, 0.0
    mean /= total
    second /= total
    return max(0.0, second - mean * mean), mean


class DesignCache:
    """Geometry and refit risks for every count vector of one sample size."""

    def __init__(self, design, n, max_depth):
        self.design = design
        self.n = n
        self.max_depth = max_depth
        self.response = design["response"]
        self.n_atoms = len(self.response)
        self.draws = list(compositions(n, self.n_atoms))
        self.by_mask = {}
        self.champs = []
        self.sst = []
        self.risk = {}
        self.prediction = {}
        for draw in self.draws:
            geometries, sst = fitted_geometry(design["name"], draw, max_depth, True)
            self.champs.append(geometries)
            self.sst.append(sst)
            self.by_mask.setdefault(_support_mask(draw), []).append(len(self.champs) - 1)

    def winner(self, draw_index, lam, sst):
        geometry, _tied, objective = select_geometry(self.champs[draw_index], lam, sst)
        return geometry, objective

    def refit(self, counts, query, lam):
        updated = list(counts)
        updated[query] += 1
        updated = tuple(updated)
        key = (updated, float(lam))
        if key not in self.risk:
            geometries, sst = fitted_geometry(self.design["name"], updated, self.max_depth, True)
            geometry, _tied, _objective = select_geometry(geometries, lam, sst)
            self.risk[key] = population_risk(
                geometry.prediction, self.response, self.design["evaluation"]
            )
        return self.risk[key]


def _draw_indexes(cache, counts):
    mask = _support_mask(counts)
    indexes = []
    submask = mask
    while True:
        indexes.extend(cache.by_mask.get(submask, ()))
        if submask == 0:
            break
        submask = (submask - 1) & mask
    return indexes


def _normalize(mass):
    total = sum(mass.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in mass.items()}


def _add_mass(mass, geometry, probability):
    key = (structure_text(geometry.structure), geometry.prediction)
    mass[key] = mass.get(key, 0.0) + probability


def bootstrap_laws(cache, counts, lam):
    """Primary bootstrap, support-conditional bootstrap, and fixed-SST bootstrap.

    One pass over the draws. The support-conditional law is renormalized.
    Fixed SST uses the original sample's SST in the penalty and the draw's SSE.
    """
    original_sst = total_sum_of_squares(counts, cache.response)
    required = _support_mask(counts)
    total = sum(counts)
    empirical = [count / total for count in counts]
    standard = {}
    fixed = {}
    support = {}
    omitted = 0.0
    for draw_index in _draw_indexes(cache, counts):
        probability = multinomial_probability(cache.draws[draw_index], empirical)
        if probability <= 0:
            continue
        standard_winner, _objective = cache.winner(draw_index, lam, cache.sst[draw_index])
        fixed_winner, _fixed_objective = cache.winner(draw_index, lam, original_sst)
        _add_mass(standard, standard_winner, probability)
        _add_mass(fixed, fixed_winner, probability)
        if (_support_mask(cache.draws[draw_index]) & required) == required:
            _add_mass(support, standard_winner, probability)
        else:
            omitted += probability
    return {
        "standard": standard,
        "fixed_sst": fixed,
        "support": _normalize(support),
        "omission_probability": omitted,
    }


def mixture_variance(mass, atom_index):
    variance, _mean = _variance(
        (prediction[atom_index], probability) for (_structure, prediction), probability in mass.items()
    )
    return variance


def variance_parts(mass, atom_index):
    """total = between-structure + within-structure, for one input atom."""
    grouped = {}
    for (structure, prediction), probability in mass.items():
        bucket = grouped.setdefault(structure, [])
        bucket.append((prediction[atom_index], probability))
    total_probability = sum(probability for pairs in grouped.values() for _value, probability in pairs)
    if total_probability <= 0:
        return {"total": 0.0, "between": 0.0, "within": 0.0}
    global_mean = 0.0
    for pairs in grouped.values():
        for value, probability in pairs:
            global_mean += probability * value
    global_mean /= total_probability
    between = 0.0
    within = 0.0
    total = 0.0
    for pairs in grouped.values():
        probability = sum(item[1] for item in pairs)
        mean = sum(value * weight for value, weight in pairs) / probability
        second = sum(value * value * weight for value, weight in pairs) / probability
        between += probability * (mean - global_mean) ** 2
        within += probability * max(0.0, second - mean * mean)
        for value, weight in pairs:
            total += weight * (value - global_mean) ** 2
    return {"total": total, "between": between, "within": within}


def _scores_from_mass(mass, n_atoms):
    return [mixture_variance(mass, index) for index in range(n_atoms)]


def _committee(geometries, lam, sst, epsilon):
    _winner, _tied, optimal = select_geometry(geometries, lam, sst)
    # The same formula at a zero optimum. (1 + epsilon) * 0 stays 0.
    bound = (1.0 + float(epsilon)) * optimal
    members = [
        geometry
        for geometry in geometries
        if penalized(geometry, lam, sst) <= bound + 1e-7
    ]
    return members, optimal, bound


def _predictive_variance(members, atom_index):
    if not members:
        return 0.0
    mean = sum(member.prediction[atom_index] for member in members) / len(members)
    return sum((member.prediction[atom_index] - mean) ** 2 for member in members) / len(members)


def _category(eligible, scores):
    if not eligible:
        return "no_eligible"
    if len(eligible) == 1:
        return "exactly_one"
    maximizers, best = _maximizers(scores, eligible)
    if best <= 1e-12:
        return "zero_variance"
    if len(maximizers) > 1:
        return "tied_positive"
    return "unique_maximizer"


def entry_epsilon(objective, optimal):
    if optimal <= 1e-15:
        return 0.0 if objective <= 1e-8 else None
    return max(0.0, objective / optimal - 1.0)


def _at_epsilon(geometries, lam, sst, epsilon, eligible, cache, counts):
    members, optimal, _bound = _committee(geometries, lam, sst, epsilon)
    scores = [_predictive_variance(members, index) for index in range(cache.n_atoms)]
    signatures = {member.signature for member in members}
    structures = {structure_text(member.structure) for member in members}
    if not eligible:
        return {
            "members": len(members),
            "structures": structures,
            "signatures": len(signatures),
            "disagreement": max(scores) > 1e-12,
            "maximizers": None,
            "query": None,
            "risk": None,
            "optimal": optimal,
        }
    maximizers, _best = _maximizers(scores, eligible)
    query = min(maximizers)
    return {
        "members": len(members),
        "structures": structures,
        "signatures": len(signatures),
        "disagreement": max(scores) > 1e-12,
        "maximizers": frozenset(maximizers),
        "query": query,
        "risk": cache.refit(counts, query, lam),
        "optimal": optimal,
    }


def epsilon_transitions(cache, counts, lam):
    """First tolerance at which each listed event happens. None means never."""
    geometries, sst = fitted_geometry(cache.design["name"], counts, cache.max_depth, True)
    eligible = _eligible(counts)
    _members, optimal, _bound = _committee(geometries, lam, sst, 0.0)
    raw = [0.0]
    for geometry in geometries:
        epsilon = entry_epsilon(penalized(geometry, lam, sst), optimal)
        if epsilon is not None:
            raw.append(epsilon)
    raw.sort()
    merged = [0.0]
    for epsilon in raw:
        if epsilon > merged[-1] + 1e-10:
            merged.append(epsilon)
    snapshots = [
        _at_epsilon(geometries, lam, sst, epsilon, eligible, cache, counts) for epsilon in merged
    ]
    base = snapshots[0]

    def first(predicate):
        for epsilon, snapshot in zip(merged, snapshots):
            if predicate(snapshot):
                return epsilon
        return None

    return {
        "optimal_objective": optimal,
        "sst": sst,
        "zero_objective": optimal <= 1e-15,
        "first_extra_structure": first(lambda snapshot: snapshot["structures"] != base["structures"]),
        "first_disagreement": first(lambda snapshot: snapshot["disagreement"]),
        "first_maximizer_change": first(
            lambda snapshot: snapshot["maximizers"] != base["maximizers"] and snapshot["maximizers"] is not None
        ),
        "first_query_change": first(
            lambda snapshot: snapshot["query"] != base["query"] and snapshot["query"] is not None
        ),
        "first_risk_change": first(
            lambda snapshot: snapshot["risk"] is not None
            and base["risk"] is not None
            and abs(snapshot["risk"] - base["risk"]) > 1e-10
        ),
        "thresholds": merged,
    }


def evaluate_counts(cache, counts, lam, epsilon, laws=None):
    geometries, sst = fitted_geometry(cache.design["name"], counts, cache.max_depth, True)
    initial, _tied, optimal = select_geometry(geometries, lam, sst)
    initial_risk = population_risk(initial.prediction, cache.response, cache.design["evaluation"])
    eligible = _eligible(counts)
    members, _optimal, bound = _committee(geometries, lam, sst, epsilon)
    unreal_scores = [_predictive_variance(members, index) for index in range(cache.n_atoms)]
    if laws is None:
        laws = bootstrap_laws(cache, counts, lam)
    bootstrap_scores = _scores_from_mass(laws["standard"], cache.n_atoms)
    fixed_scores = _scores_from_mass(laws["fixed_sst"], cache.n_atoms)
    support_scores = _scores_from_mass(laws["support"], cache.n_atoms) if laws["support"] else None
    category = _category(eligible, unreal_scores)
    if not eligible:
        acquisition = {
            "unreal_index": initial_risk,
            "unreal_uniform": initial_risk,
            "bootstrap_index": initial_risk,
            "bootstrap_uniform": initial_risk,
            "fixed_sst_index": initial_risk,
            "support_index": initial_risk,
            "passive": initial_risk,
            "oracle": initial_risk,
        }
        tie = None
        parts = None
    else:
        unreal_tied, _best = _maximizers(unreal_scores, eligible)
        bootstrap_tied, _best = _maximizers(bootstrap_scores, eligible)
        fixed_tied, _best = _maximizers(fixed_scores, eligible)
        query_risks = {index: cache.refit(counts, index, lam) for index in eligible}
        passive = sum(query_risks.values()) / len(eligible)
        oracle_query = min(eligible, key=lambda index: (query_risks[index], index))

        def pick(tied, scores):
            return query_risks[min(tied)], sum(query_risks[index] for index in tied) / len(tied)

        unreal_index, unreal_uniform = pick(unreal_tied, unreal_scores)
        bootstrap_index, bootstrap_uniform = pick(bootstrap_tied, bootstrap_scores)
        fixed_index, _fixed_uniform = pick(fixed_tied, fixed_scores)
        if support_scores is None:
            support_index = None
        else:
            support_tied, _best = _maximizers(support_scores, eligible)
            support_index = query_risks[min(support_tied)]
        acquisition = {
            "unreal_index": unreal_index,
            "unreal_uniform": unreal_uniform,
            "bootstrap_index": bootstrap_index,
            "bootstrap_uniform": bootstrap_uniform,
            "fixed_sst_index": fixed_index,
            "support_index": support_index,
            "passive": passive,
            "oracle": query_risks[oracle_query],
        }
        risks = [query_risks[index] for index in unreal_tied]
        tie = {
            "index_risk": query_risks[min(unreal_tied)],
            "uniform_risk": sum(risks) / len(risks),
            "min_risk": min(risks),
            "max_risk": max(risks),
            "n_tied": len(unreal_tied),
        }
        parts = []
        for index in eligible:
            part = variance_parts(laws["standard"], index)
            part["atom"] = index
            part["gap"] = part["total"] - part["between"] - part["within"]
            parts.append(part)
    signatures = {member.signature for member in members}
    return {
        "counts": counts,
        "sst": sst,
        "zero_sst": sst <= 1e-12,
        "optimal_objective": optimal,
        "initial_risk": initial_risk,
        "eligible": eligible,
        "category": category,
        "committee_size": len(members),
        "unique_signatures": len(signatures),
        "no_disagreement": len(signatures) <= 1,
        "bound": bound,
        "acquisition": acquisition,
        "tie": tie,
        "parts": parts,
        "omission_probability": laws["omission_probability"],
        "laws": laws,
    }


def average_design(cache, lam, epsilons, sampling):
    """Conditional and unconditional risks. Baselines do not depend on epsilon."""
    if abs(epsilons[0]) > 1e-15:
        raise ValueError("the first grid point must be epsilon 0")
    states = []
    for counts in cache.draws:
        probability = multinomial_probability(counts, sampling)
        if probability <= 0:
            continue
        laws = bootstrap_laws(cache, counts, lam)
        transitions = epsilon_transitions(cache, counts, lam)
        per_epsilon = []
        for epsilon in epsilons:
            outcome = evaluate_counts(cache, counts, lam, epsilon, laws)
            outcome.pop("laws")
            per_epsilon.append(outcome)
        states.append(
            {
                "probability": probability,
                "counts": counts,
                "transitions": transitions,
                "by_epsilon": per_epsilon,
            }
        )
    rows = [_aggregate(states, index, epsilon) for index, epsilon in enumerate(epsilons)]
    return {
        "grid": rows,
        "sweep": sweep_states(cache, lam, states),
        "examples": examples_from_states(states),
    }


def _aggregate(states, epsilon_index, epsilon):
    keys = (
        "unreal_index",
        "unreal_uniform",
        "bootstrap_index",
        "bootstrap_uniform",
        "fixed_sst_index",
        "support_index",
        "passive",
        "oracle",
    )
    total = {key: 0.0 for key in keys}
    query = {key: 0.0 for key in keys}
    query_probability = 0.0
    no_query_probability = 0.0
    no_query_initial = 0.0
    categories = {}
    zero_sst = {"probability": 0.0, "risk_gap_passive": 0.0, "risk_gap_bootstrap": 0.0}
    positive_silent = {"probability": 0.0, "risk_gap_passive": 0.0, "risk_gap_bootstrap": 0.0}
    unique = {"probability": 0.0, "gap_passive": 0.0, "gap_bootstrap": 0.0}
    decomposition_gap = 0.0
    omission = 0.0
    between_share_weight = 0.0
    between_share = 0.0
    within_share = 0.0
    for state in states:
        probability = state["probability"]
        outcome = state["by_epsilon"][epsilon_index]
        acquisition = outcome["acquisition"]
        initial = outcome["initial_risk"]
        eligible = bool(outcome["eligible"])
        for key in keys:
            value = acquisition[key]
            if value is None:
                continue
            total[key] += probability * value
            if eligible:
                query[key] += probability * value
        omission += probability * outcome["omission_probability"]
        if not eligible:
            no_query_probability += probability
            no_query_initial += probability * initial
            _add_category(categories, outcome["category"], probability, 0.0, 0.0)
        else:
            query_probability += probability
            gap_passive = acquisition["unreal_index"] - acquisition["passive"]
            gap_bootstrap = acquisition["unreal_index"] - acquisition["bootstrap_index"]
            _add_category(categories, outcome["category"], probability, probability * gap_passive, probability * gap_bootstrap)
            if outcome["category"] == "unique_maximizer":
                unique["probability"] += probability
                unique["gap_passive"] += probability * gap_passive
                unique["gap_bootstrap"] += probability * gap_bootstrap
        if outcome["zero_sst"]:
            zero_sst["probability"] += probability
            if eligible:
                zero_sst["risk_gap_passive"] += probability * (
                    acquisition["unreal_index"] - acquisition["passive"]
                )
                zero_sst["risk_gap_bootstrap"] += probability * (
                    acquisition["unreal_index"] - acquisition["bootstrap_index"]
                )
        elif outcome["no_disagreement"]:
            positive_silent["probability"] += probability
            if eligible:
                positive_silent["risk_gap_passive"] += probability * (
                    acquisition["unreal_index"] - acquisition["passive"]
                )
                positive_silent["risk_gap_bootstrap"] += probability * (
                    acquisition["unreal_index"] - acquisition["bootstrap_index"]
                )
        if outcome["parts"]:
            for part in outcome["parts"]:
                if part["total"] <= 1e-12:
                    continue
                weight = probability * part["total"]
                between_share_weight += weight
                between_share += weight * part["between"] / part["total"]
                within_share += weight * part["within"] / part["total"]
                decomposition_gap = max(decomposition_gap, abs(part["gap"]))
    conditional = {
        key: (None if query_probability <= 0 or (key == "support_index" and query[key] == 0 and total[key] == 0) else query[key] / query_probability)
        for key in keys
    }
    # support_index is None only when the law is empty, which is not expected.
    identity = {}
    for baseline in ("passive", "bootstrap_index"):
        conditional_gap = conditional["unreal_index"] - conditional[baseline]
        unconditional_gap = total["unreal_index"] - total[baseline]
        identity[baseline] = {
            "conditional_gap": conditional_gap,
            "unconditional_gap": unconditional_gap,
            "scaled_conditional_gap": conditional_gap * query_probability,
            "identity_gap": unconditional_gap - conditional_gap * query_probability,
        }
    if unique["probability"]:
        unique["mean_gap_passive"] = unique["gap_passive"] / unique["probability"]
        unique["mean_gap_bootstrap"] = unique["gap_bootstrap"] / unique["probability"]
    return {
        "epsilon": epsilon,
        "query_probability": query_probability,
        "no_query_probability": no_query_probability,
        "no_query_initial_risk": None if no_query_probability <= 0 else no_query_initial / no_query_probability,
        "unconditional": total,
        "conditional": conditional,
        "identity": identity,
        "categories": categories,
        "zero_sst": zero_sst,
        "positive_sst_no_disagreement": positive_silent,
        "unique_maximizer": unique,
        "omission_probability": omission,
        "between_share": None if between_share_weight <= 0 else between_share / between_share_weight,
        "within_share": None if between_share_weight <= 0 else within_share / between_share_weight,
        "max_decomposition_gap": decomposition_gap,
    }


def _add_category(categories, name, probability, gap_passive, gap_bootstrap):
    bucket = categories.setdefault(
        name,
        {"probability": 0.0, "gap_passive": 0.0, "gap_bootstrap": 0.0},
    )
    bucket["probability"] += probability
    bucket["gap_passive"] += gap_passive
    bucket["gap_bootstrap"] += gap_bootstrap


def sweep_states(cache, lam, states):
    """Walk every model-entry threshold already computed for these states."""
    events = []
    base_u = 0.0
    base_b = 0.0
    base_p = 0.0
    transition_mass = {
        "extra_structure": [],
        "disagreement": [],
        "maximizer": [],
        "query": [],
        "risk": [],
    }
    zero_objective_probability = 0.0
    for state in states:
        probability = state["probability"]
        outcome0 = state["by_epsilon"][0]
        transitions = state["transitions"]
        counts = state["counts"]
        base_u += probability * outcome0["acquisition"]["unreal_index"]
        base_b += probability * outcome0["acquisition"]["bootstrap_index"]
        base_p += probability * outcome0["acquisition"]["passive"]
        if transitions["zero_objective"]:
            zero_objective_probability += probability
        for name, key in (
            ("extra_structure", "first_extra_structure"),
            ("disagreement", "first_disagreement"),
            ("maximizer", "first_maximizer_change"),
            ("query", "first_query_change"),
            ("risk", "first_risk_change"),
        ):
            transition_mass[name].append((transitions[key], probability))
        current = outcome0["acquisition"]["unreal_index"]
        geometries, sst = fitted_geometry(cache.design["name"], counts, cache.max_depth, True)
        eligible = outcome0["eligible"]
        for epsilon in transitions["thresholds"]:
            if epsilon <= 1e-15:
                continue
            snapshot = _at_epsilon(geometries, lam, sst, epsilon, eligible, cache, counts)
            risk = snapshot["risk"] if snapshot["risk"] is not None else outcome0["initial_risk"]
            if abs(risk - current) > 1e-10:
                events.append((epsilon, probability * (risk - current)))
                current = risk
    merged_events = _coalesce(events)
    intervals = _advantage_intervals(base_u, base_b, base_p, merged_events)
    return {
        "epsilon0": {"unreal": base_u, "bootstrap": base_b, "passive": base_p},
        "advantage_intervals": intervals,
        "transition_buckets": {name: _buckets(pairs) for name, pairs in transition_mass.items()},
        "zero_objective_probability": zero_objective_probability,
        "n_risk_events": len(events),
    }


def _coalesce(events):
    merged = []
    for epsilon, delta in sorted(events, key=lambda item: item[0]):
        if merged and abs(epsilon - merged[-1][0]) <= 1e-10:
            merged[-1][1] += delta
        else:
            merged.append([epsilon, delta])
    return merged


def _advantage_intervals(unreal, bootstrap, passive, events):
    """Intervals of epsilon where UNREAL is strictly below both baselines.

    The risk is constant between events. An interval is opened when a jump
    enters that region and closed when a later jump leaves it.
    """
    target = min(bootstrap, passive)
    start = 0.0 if unreal < target - 1e-9 else None
    current = unreal
    level = unreal
    found = []
    for epsilon, delta in events:
        nxt = current + delta
        if start is not None and not (nxt < target - 1e-9):
            found.append({"lo": start, "hi": epsilon, "unreal": level, "bootstrap": bootstrap, "passive": passive})
            start = None
        elif start is not None and abs(nxt - level) > 1e-10:
            found.append({"lo": start, "hi": epsilon, "unreal": level, "bootstrap": bootstrap, "passive": passive})
            start = epsilon
            level = nxt
        elif start is None and nxt < target - 1e-9:
            start = epsilon
            level = nxt
        current = nxt
    if start is not None:
        found.append({"lo": start, "hi": None, "unreal": level, "bootstrap": bootstrap, "passive": passive})
    inside_unit = [row for row in found if row["lo"] < 1.0 - 1e-12]
    above_unit = [row for row in found if row["lo"] >= 1.0 - 1e-12 or (row["hi"] is None and row["lo"] >= 1.0)]
    return {"any": found, "unit_interval": inside_unit, "diagnostic_above_one": above_unit}


def _buckets(pairs):
    buckets = {"at_0": 0.0, "in_unit": 0.0, "above_one": 0.0, "never": 0.0}
    for epsilon, probability in pairs:
        if epsilon is None:
            buckets["never"] += probability
        elif epsilon <= 1e-12:
            buckets["at_0"] += probability
        elif epsilon <= 1.0 + 1e-12:
            buckets["in_unit"] += probability
        else:
            buckets["above_one"] += probability
    return buckets


def examples_from_states(states, limit=5):
    """Largest probability-weighted gaps, plus one high-probability state per category."""
    ranked = []
    by_category = {}
    for state in states:
        outcome = state["by_epsilon"][0]
        if not outcome["eligible"]:
            continue
        gap = outcome["acquisition"]["unreal_index"] - outcome["acquisition"]["passive"]
        contribution = state["probability"] * gap
        ranked.append((abs(contribution), contribution, state["probability"], outcome["counts"]))
        current = by_category.get(outcome["category"])
        if current is None or state["probability"] > current[0]:
            by_category[outcome["category"]] = (state["probability"], contribution, outcome)
    ranked.sort(key=lambda item: item[0], reverse=True)
    by_counts = {}
    for state in states:
        outcome = state["by_epsilon"][0]
        if outcome["eligible"]:
            by_counts[outcome["counts"]] = outcome
    largest = []
    for _magnitude, contribution, probability, counts in ranked[:limit]:
        largest.append(_public_outcome(by_counts[counts], probability, contribution))
    return {
        "largest_contributions": largest,
        "by_category": {
            name: _public_outcome(outcome, probability, contribution)
            for name, (probability, contribution, outcome) in by_category.items()
        },
    }


def _public_outcome(outcome, probability, contribution):
    return {
        "counts": list(outcome["counts"]),
        "probability": probability,
        "category": outcome["category"],
        "sst": outcome["sst"],
        "optimal_objective": outcome["optimal_objective"],
        "eligible": outcome["eligible"],
        "committee_size": outcome["committee_size"],
        "unique_signatures": outcome["unique_signatures"],
        "acquisition": outcome["acquisition"],
        "tie": outcome["tie"],
        "contribution_vs_passive": contribution,
        "parts": outcome["parts"],
    }
