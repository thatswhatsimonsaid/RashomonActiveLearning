"""Rational enumeration for Design B.

Trees, leaf means, multinomial weights, variances, and population risks are
exact. This file does not import the Stage 3 enumerator. A unit test compares
the two catalogs on shared count states.

Depth 2 on three binary features has 28 candidate shapes. A tree is legal when
every leaf contains at least one observed row. A leaf-leaf split whose two
means are equal is dropped. On this design distinct means differ by at least
1/72, so that rule is the same as PySORTD's 1e-4 trivial-split test.

The objective is SSE + λ·SST·(number of leaves). The Rashomon set at tolerance
ε contains every legal tree whose objective is at most (1+ε) times the optimum,
including equality. Acquisition scores are the variance of leaf predictions.
The primary tie-break is the smallest atom index. The final ERM tie-break is
the lowest objective, then fewer leaves, then structure order.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import gcd


N_ATOMS = 8
RESPONSE = (-3, -3, -1, -1, 1, 4, 1, 4)
ATOMS = tuple(((index >> 2) & 1, (index >> 1) & 1, index & 1) for index in range(N_ATOMS))
REGIMES = ((0, 1), (2, 3), (4, 6), (5, 7))
REGIME_NAMES = ("x1=0,x2=0", "x1=0,x2=1", "x1=1,x3=0", "x1=1,x3=1")


def lcm(left, right):
    return left // gcd(left, right) * right


def lcm_upto(limit):
    value = 1
    for item in range(1, limit + 1):
        value = lcm(value, item)
    return value


def structure_key(structure):
    if structure[0] == "leaf":
        return (0,)
    return (1, structure[1], structure_key(structure[2]), structure_key(structure[3]))


def structure_text(structure):
    if structure[0] == "leaf":
        return "leaf"
    return f"[{structure[1]} {structure_text(structure[2])} | {structure_text(structure[3])}]"


def all_shapes():
    """Every depth-2 tree on features 0, 1, 2. No feature is reused on a path."""
    features = (0, 1, 2)
    shapes = [("leaf",)]
    for feature in features:
        shapes.append(("split", feature, ("leaf",), ("leaf",)))
    for feature in features:
        remaining = [other for other in features if other != feature]
        for child in remaining:
            shapes.append(("split", feature, ("split", child, ("leaf",), ("leaf",)), ("leaf",)))
            shapes.append(("split", feature, ("leaf",), ("split", child, ("leaf",), ("leaf",))))
        for left in remaining:
            for right in remaining:
                shapes.append(
                    (
                        "split",
                        feature,
                        ("split", left, ("leaf",), ("leaf",)),
                        ("split", right, ("leaf",), ("leaf",)),
                    )
                )
    return tuple(shapes)


SHAPES = all_shapes()
FACT = [1]
for _value in range(1, 12):
    FACT.append(FACT[-1] * _value)


def multinomial(total, counts):
    value = FACT[total]
    for count in counts:
        value //= FACT[count]
    return value


def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def fit_node(node, reachable, counts, denominator):
    """Return (sse, n_leaves, pred_nums, trivial) or None if a leaf is empty.

    pred_nums maps an atom index to an integer mean with the given denominator.
    """
    if node[0] == "leaf":
        weight = 0
        total_y = 0
        total_yy = 0
        for index in reachable:
            count = counts[index]
            if count:
                label = RESPONSE[index]
                weight += count
                total_y += count * label
                total_yy += count * label * label
        if weight == 0:
            return None
        if (total_y * denominator) % weight != 0:
            raise RuntimeError("leaf mean is not an integer on the design denominator")
        sse = Fraction(total_yy * weight - total_y * total_y, weight)
        mean = (total_y * denominator) // weight
        return sse, 1, {index: mean for index in reachable}, False
    feature = node[1]
    left_atoms = tuple(index for index in reachable if ATOMS[index][feature] == 0)
    right_atoms = tuple(index for index in reachable if ATOMS[index][feature] == 1)
    left = fit_node(node[2], left_atoms, counts, denominator)
    right = fit_node(node[3], right_atoms, counts, denominator)
    if left is None or right is None:
        return None
    trivial = left[3] or right[3]
    if node[2][0] == "leaf" and node[3][0] == "leaf":
        left_mean = next(iter(left[2].values()))
        right_mean = next(iter(right[2].values()))
        if left_mean == right_mean:
            trivial = True
    prediction = left[2].copy()
    prediction.update(right[2])
    return left[0] + right[0], left[1] + right[1], prediction, trivial


@dataclass(frozen=True)
class Tree:
    structure: tuple
    text: str
    key: tuple
    prediction: tuple
    sqerr: tuple
    leaves: int
    sse: Fraction


def fit_counts(counts, denominator):
    """Legal non-trivial trees and the sample SST for one count vector."""
    trees = []
    root = tuple(range(N_ATOMS))
    for shape in SHAPES:
        fitted = fit_node(shape, root, counts, denominator)
        if fitted is None or fitted[3]:
            continue
        sse, leaves, pred_map, _trivial = fitted
        prediction = tuple(pred_map[index] for index in range(N_ATOMS))
        sqerr = tuple((prediction[index] - RESPONSE[index] * denominator) ** 2 for index in range(N_ATOMS))
        trees.append(
            Tree(
                structure=shape,
                text=structure_text(shape),
                key=(leaves, structure_key(shape)),
                prediction=prediction,
                sqerr=sqerr,
                leaves=leaves,
                sse=sse,
            )
        )
    weight = sum(counts)
    total_y = 0
    total_yy = 0
    for index, count in enumerate(counts):
        label = RESPONSE[index]
        total_y += count * label
        total_yy += count * label * label
    sst = Fraction(total_yy * weight - total_y * total_y, weight)
    return tuple(trees), sst


def objective(tree, sst, lam):
    return tree.sse + lam * sst * tree.leaves


def select_tree(trees, sst, lam):
    """Lowest objective, then fewer leaves, then structure order. Exact equality."""
    ranked = sorted(trees, key=lambda tree: (objective(tree, sst, lam), tree.key))
    best = ranked[0]
    best_objective = objective(best, sst, lam)
    tied = [tree for tree in trees if objective(tree, sst, lam) == best_objective]
    tied.sort(key=lambda tree: tree.key)
    return tied[0], tuple(tied), best_objective


def risk_num(sqerr):
    """Numerator of the uniform population risk. Denominator is N_ATOMS * DEN^2."""
    return sum(sqerr)


class Catalog:
    """Every count vector of size n and of size n+1, fitted once."""

    def __init__(self, n):
        if n < 1:
            raise ValueError("n must be positive")
        self.n = n
        self.denominator = lcm_upto(n + 1)
        # Averages run over at most 7 tied queries and at most 28 tied optima.
        self.tie_den = lcm_upto(28)
        self.risk_den = N_ATOMS * self.denominator * self.denominator
        self.states = tuple(compositions(n, N_ATOMS))
        self.by_counts = {}
        self.refit = {}
        for counts in self.states:
            self.by_counts[counts] = fit_counts(counts, self.denominator)
        for counts in compositions(n + 1, N_ATOMS):
            self.refit[counts] = fit_counts(counts, self.denominator)
        self.state_mass = tuple(multinomial(n, counts) for counts in self.states)
        if sum(self.state_mass) != N_ATOMS**n:
            raise RuntimeError("multinomial coefficients do not sum to 8^n")


def pack_mean(risk_numbers, tie_den):
    count = len(risk_numbers)
    if tie_den % count != 0:
        raise RuntimeError("tie denominator does not divide the maximizer count")
    return sum(risk_numbers) * (tie_den // count)


def _scores(predictions):
    """Integer scores proportional to predictive variance, one per atom."""
    count = len(predictions)
    totals = [0] * N_ATOMS
    squares = [0] * N_ATOMS
    for prediction in predictions:
        for atom, value in enumerate(prediction):
            totals[atom] += value
            squares[atom] += value * value
    return [count * squares[atom] - totals[atom] * totals[atom] for atom in range(N_ATOMS)]


def _choose(scores, eligible, rank):
    best = max(scores[atom] for atom in eligible)
    tied = [atom for atom in eligible if scores[atom] == best]
    if rank is None:
        return tuple(sorted(tied))
    chosen = min(tied, key=lambda atom: (rank[atom], atom))
    return (chosen,)


def _entry_groups(trees, sst, lam):
    _winner, _tied, optimal = select_tree(trees, sst, lam)
    groups = defaultdict(list)
    gaps = []
    objectives = [(tree, objective(tree, sst, lam)) for tree in trees]
    for tree, value in objectives:
        gaps.append(value)
        if optimal == 0:
            if value == 0:
                groups[Fraction(0)].append(tree)
            continue
        if value <= optimal:
            groups[Fraction(0)].append(tree)
        else:
            groups[(value - optimal) / optimal].append(tree)
    positive = []
    for left, right in zip(sorted(set(gaps)), sorted(set(gaps))[1:]):
        if right > left:
            positive.append(right - left)
    return groups, optimal, min(positive) if positive else None


def sqerr_fractions(sqerr, denominator):
    scale = denominator * denominator
    return tuple(Fraction(value, scale) for value in sqerr)


@dataclass
class RuleSweep:
    name: str
    base_packed: int
    deltas: dict


def evaluate(catalog, lam, ranks, uniform_erm=False):
    """One lambda. Returns packed population numerators and per-state records.

    A packed numerator is risk * risk_den * tie_den. Every rule shares that
    denominator, so comparisons of packed integers are exact.
    """
    lam = Fraction(lam)
    n = catalog.n
    tie_den = catalog.tie_den
    winner_pred = {}
    optima_pred = {}
    refit_cache = {}
    min_objective_gap = None
    min_score_gap = None
    min_bound_gap = None
    optima_tie_mass = 0
    bootstrap_tie_weight = 0
    bootstrap_total_weight = 0

    def remember_gap(gap):
        nonlocal min_objective_gap
        if gap is None or gap == 0:
            return
        if min_objective_gap is None or gap < min_objective_gap:
            min_objective_gap = gap

    for counts, (trees, sst) in catalog.by_counts.items():
        winner, tied, _objective = select_tree(trees, sst, lam)
        winner_pred[counts] = winner.prediction
        optima_pred[counts] = tuple(tree.prediction for tree in tied)
        _groups, _optimal, gap = _entry_groups(trees, sst, lam)
        remember_gap(gap)

    def cached_refit(counts, atom):
        """Squared-error numerators of the tie-broken tree, or of every optimum."""
        key = (counts, atom, uniform_erm)
        if key not in refit_cache:
            updated = list(counts)
            updated[atom] += 1
            trees, sst = catalog.refit[tuple(updated)]
            winner, tied, _objective = select_tree(trees, sst, lam)
            chosen = tied if uniform_erm else (winner,)
            refit_cache[key] = tuple(tree.sqerr for tree in chosen)
        return refit_cache[key]

    def mean_sqerr(counts, atoms):
        """Uniform average, over the listed queries and any tied refit optima, of (pred-y)^2."""
        scale = catalog.denominator * catalog.denominator
        acc = [Fraction(0) for _ in range(N_ATOMS)]
        for atom in atoms:
            vectors = cached_refit(counts, atom)
            share = Fraction(1, len(vectors) * len(atoms))
            for vector in vectors:
                for index, value in enumerate(vector):
                    acc[index] += share * Fraction(value, scale)
        return tuple(acc)

    def packed_query(counts, atoms):
        vector = mean_sqerr(counts, atoms)
        # risk = sum(vector) / N_ATOMS, and risk_den = N_ATOMS * denominator^2.
        packed = sum(vector) * (catalog.denominator ** 2) * tie_den
        if packed.denominator != 1:
            raise RuntimeError("packed risk is not an integer")
        return int(packed)

    # Bootstrap winner tables are shared by every initial state.
    # The inner loop below fills scores per initial state.
    records = []
    rule_names = [f"unreal_{name}" for name in ranks] + ["unreal_signature_index", "unreal_uniform", "passive"]
    rule_names += [f"bootstrap_{name}" for name in ranks] + ["bootstrap_uniform", "bootstrap_mixture_index"]
    sweeps = {name: RuleSweep(name, 0, defaultdict(int)) for name in rule_names if name.startswith("unreal")}

    total_weight_target = n**n
    mixture_scale = lcm_upto(28)
    for mass, counts in zip(catalog.state_mass, catalog.states):
        trees, sst = catalog.by_counts[counts]
        groups, optimal, _gap = _entry_groups(trees, sst, lam)
        eligible = [atom for atom, count in enumerate(counts) if count == 0]
        if not eligible:
            _winner, _tied, _objective = select_tree(trees, sst, lam)
            chosen = _tied if uniform_erm else (_winner,)
            scale = catalog.denominator * catalog.denominator
            acc = [Fraction(0) for _ in range(N_ATOMS)]
            share = Fraction(1, len(chosen))
            for tree in chosen:
                for index, value in enumerate(tree.sqerr):
                    acc[index] += share * Fraction(value, scale)
            vector = tuple(acc)
            packed_value = sum(vector) * scale * tie_den
            packed = int(packed_value)
            row = {
                "counts": counts,
                "mass": mass,
                "eligible": (),
                "packed": {name: packed for name in rule_names},
                "sqerr": {name: vector for name in ("unreal_index", "bootstrap_index", "passive", "unreal_uniform", "bootstrap_uniform")},
                "queries": {},
                "optimal": optimal,
                "sst": sst,
            }
            for name, sweep in sweeps.items():
                sweep.base_packed += mass * packed
            records.append(row)
            continue

        # Bootstrap scores for this empirical distribution.
        support = [atom for atom in range(N_ATOMS) if counts[atom]]
        sum_primary = [0] * N_ATOMS
        sum_sq_primary = [0] * N_ATOMS
        sum_mixture = [0] * N_ATOMS
        sum_sq_mixture = [0] * N_ATOMS
        seen_weight = 0
        tied_weight = 0
        for draw in compositions(n, len(support)):
            weight = multinomial(n, draw)
            for atom, count in zip(support, draw):
                weight *= counts[atom] ** count
            if weight == 0:
                continue
            full = [0] * N_ATOMS
            for atom, count in zip(support, draw):
                full[atom] = count
            full = tuple(full)
            prediction = winner_pred[full]
            optima = optima_pred[full]
            seen_weight += weight
            if len(optima) > 1:
                tied_weight += weight
            for atom in eligible:
                value = prediction[atom]
                sum_primary[atom] += weight * value
                sum_sq_primary[atom] += weight * value * value
            scale = mixture_scale // len(optima)
            for prediction in optima:
                for atom in eligible:
                    value = prediction[atom]
                    sum_mixture[atom] += weight * scale * value
                    sum_sq_mixture[atom] += weight * scale * value * value
        if seen_weight != total_weight_target:
            raise RuntimeError(f"bootstrap weights sum to {seen_weight}, expected {total_weight_target}")
        bootstrap_tie_weight += mass * tied_weight
        bootstrap_total_weight += mass * total_weight_target
        primary_scores = [
            seen_weight * sum_sq_primary[atom] - sum_primary[atom] ** 2 if atom in eligible else None
            for atom in range(N_ATOMS)
        ]
        mixture_weight = total_weight_target * mixture_scale
        mixture_scores = [
            mixture_weight * sum_sq_mixture[atom] - sum_mixture[atom] ** 2 if atom in eligible else None
            for atom in range(N_ATOMS)
        ]
        for left in eligible:
            for right in eligible:
                if right <= left:
                    continue
                gap = abs(primary_scores[left] - primary_scores[right])
                if gap == 0:
                    continue
                # Variance gap = score gap / (weight^2 * denominator^2).
                variance_gap = Fraction(gap, seen_weight * seen_weight * catalog.denominator * catalog.denominator)
                if min_score_gap is None or variance_gap < min_score_gap:
                    min_score_gap = variance_gap

        def apply_scores(score_row, rank):
            return _choose(score_row, eligible, rank)

        passive_atoms = tuple(eligible)
        choices = {"passive": passive_atoms}
        for name, rank in ranks.items():
            choices[f"bootstrap_{name}"] = apply_scores(primary_scores, rank)
        choices["bootstrap_uniform"] = apply_scores(primary_scores, None)
        choices["bootstrap_mixture_index"] = apply_scores(mixture_scores, ranks["index"])

        # UNREAL segments. Trees are added at their exact entry tolerances.
        ordered = sorted(groups)
        members = []
        segments = {name: [] for name in sweeps}
        query_segments = {name: [] for name in sweeps}
        previous = {name: None for name in sweeps}
        signature_seen = []
        for epsilon in ordered:
            members.extend(groups[epsilon])
            structure_scores = _scores([tree.prediction for tree in members])
            unique_predictions = []
            seen = set()
            for tree in members:
                if tree.prediction not in seen:
                    seen.add(tree.prediction)
                    unique_predictions.append(tree.prediction)
            signature_scores = _scores(unique_predictions)
            member_count = len(members)
            for left in eligible:
                for right in eligible:
                    if right <= left:
                        continue
                    gap = abs(structure_scores[left] - structure_scores[right])
                    if gap == 0:
                        continue
                    variance_gap = Fraction(
                        gap, member_count * member_count * catalog.denominator * catalog.denominator
                    )
                    if min_score_gap is None or variance_gap < min_score_gap:
                        min_score_gap = variance_gap
            queries = {}
            for name, rank in ranks.items():
                queries[f"unreal_{name}"] = apply_scores(structure_scores, rank)
            queries["unreal_uniform"] = apply_scores(structure_scores, None)
            queries["unreal_signature_index"] = apply_scores(signature_scores, ranks["index"])
            for name, atoms in queries.items():
                packed = packed_query(counts, atoms)
                if previous[name] != packed:
                    segments[name].append((epsilon, packed))
                    query_segments[name].append((epsilon, atoms))
                    previous[name] = packed
            signature_seen.append((epsilon, len(members), len(unique_predictions)))
        if optimal > 0:
            separation = None
            for tree in trees:
                value = objective(tree, sst, lam)
                slack = value - 2 * optimal
                if slack > 0 and (separation is None or slack < separation):
                    separation = slack
            if separation is not None and (min_bound_gap is None or separation < min_bound_gap):
                min_bound_gap = separation
        packed_row = {}
        sqerr_row = {}
        query_row = {}
        for name, atoms in choices.items():
            packed_row[name] = packed_query(counts, atoms)
            sqerr_row[name] = mean_sqerr(counts, atoms)
            query_row[name] = atoms
        # Epsilon-1 UNREAL values are the segment active at 1.
        for name, pieces in segments.items():
            if pieces[0][0] != 0:
                raise RuntimeError("every committee starts at epsilon 0")
            active = pieces[0][1]
            active_atoms = query_segments[name][0][1]
            for epsilon, packed in pieces:
                if epsilon <= 1:
                    active = packed
                else:
                    break
            for epsilon, atoms in query_segments[name]:
                if epsilon <= 1:
                    active_atoms = atoms
                else:
                    break
            packed_row[name] = active
            sqerr_row[name] = mean_sqerr(counts, active_atoms)
            query_row[name] = active_atoms
            sweep = sweeps[name]
            sweep.base_packed += mass * pieces[0][1]
            current = pieces[0][1]
            for epsilon, packed in pieces[1:]:
                sweep.deltas[epsilon] += mass * (packed - current)
                current = packed
        row = {
            "counts": counts,
            "mass": mass,
            "eligible": tuple(eligible),
            "packed": packed_row,
            "sqerr": sqerr_row,
            "queries": query_row,
            "segments": {name: tuple(pieces) for name, pieces in segments.items()},
            "optimal": optimal,
            "sst": sst,
            "committee_at_one": signature_seen,
            "primary_scores": {atom: primary_scores[atom] for atom in eligible},
            "members_at_zero": len(groups[Fraction(0)]),
        }
        records.append(row)
        if len(optima_pred[counts]) > 1:
            optima_tie_mass += mass

    denom = (N_ATOMS**n) * catalog.risk_den * tie_den
    summary = {}
    for name, sweep in sweeps.items():
        summary[name] = _walk(sweep, denom)
    constants = {}
    for name in rule_names:
        if name.startswith("unreal"):
            continue
        packed = sum(row["mass"] * row["packed"][name] for row in records)
        constants[name] = Fraction(packed, denom)
    return {
        "lambda": lam,
        "denominator": denom,
        "records": records,
        "sweeps": summary,
        "constants": constants,
        "min_objective_gap": min_objective_gap,
        "min_variance_gap": min_score_gap,
        "min_positive_slack_at_epsilon_one": min_bound_gap,
        "initial_optima_tie_mass": Fraction(optima_tie_mass, N_ATOMS**n),
        "bootstrap_draw_tie_probability": Fraction(bootstrap_tie_weight, bootstrap_total_weight),
        "uniform_erm": uniform_erm,
        "catalog": catalog,
    }


def _walk(sweep, denom):
    """Step function. Each piece is constant on [lo, hi) and includes lo."""
    current = sweep.base_packed
    ordered = sorted(epsilon for epsilon in sweep.deltas if epsilon > 0)
    points = [Fraction(0)] + ordered
    pieces = []
    for index, left in enumerate(points):
        right = points[index + 1] if index + 1 < len(points) else None
        pieces.append({"lo": left, "hi": right, "packed": current})
        if right is not None:
            current += sweep.deltas[right]
    for piece in pieces:
        piece["risk"] = Fraction(piece["packed"], denom)
    return pieces


def risk_at(pieces, epsilon):
    epsilon = Fraction(epsilon)
    active = pieces[0]["risk"]
    for piece in pieces:
        if piece["lo"] <= epsilon and (piece["hi"] is None or epsilon < piece["hi"]):
            active = piece["risk"]
    return active


def favorable_components(pieces, baseline):
    """Merge adjacent elementary pieces on which UNREAL is strictly below baseline."""
    raw = []
    for piece in pieces:
        advantage = baseline - piece["risk"]
        raw.append({**piece, "advantage": advantage, "favorable": advantage > 0})
    merged = []
    for piece in raw:
        if not piece["favorable"]:
            continue
        if merged and merged[-1]["hi"] == piece["lo"]:
            merged[-1]["hi"] = piece["hi"]
            merged[-1]["pieces"].append(piece)
            merged[-1]["min_advantage"] = min(merged[-1]["min_advantage"], piece["advantage"])
            merged[-1]["max_advantage"] = max(merged[-1]["max_advantage"], piece["advantage"])
        else:
            merged.append(
                {
                    "lo": piece["lo"],
                    "hi": piece["hi"],
                    "pieces": [piece],
                    "min_advantage": piece["advantage"],
                    "max_advantage": piece["advantage"],
                }
            )
    return raw, merged


def length_inside_unit(component):
    left = component["lo"]
    right = Fraction(1) if component["hi"] is None else min(component["hi"], Fraction(1))
    if right <= left or left >= 1:
        return Fraction(0)
    return right - max(left, Fraction(0))


def state_snapshot(catalog, counts, lam, epsilon, rank):
    """One count state: committee, scores, queries, and the refit ERM.

    Bootstrap masses are exact integer weights divided by n^n.
    """
    lam = Fraction(lam)
    epsilon = Fraction(epsilon)
    counts = tuple(counts)
    trees, sst = catalog.by_counts[counts]
    winner, tied, optimal = select_tree(trees, sst, lam)
    eligible = [atom for atom, count in enumerate(counts) if count == 0]
    described = []
    for tree in trees:
        value = objective(tree, sst, lam)
        if optimal == 0:
            entry = Fraction(0) if value == 0 else None
        elif value <= optimal:
            entry = Fraction(0)
        else:
            entry = (value - optimal) / optimal
        described.append(
            {
                "text": tree.text,
                "leaves": tree.leaves,
                "objective": value,
                "entry": entry,
                "prediction": tuple(Fraction(num, catalog.denominator) for num in tree.prediction),
                "in_committee": entry is not None and entry <= epsilon,
                "optimal": value == optimal,
            }
        )
    members = [tree for tree, row in zip(trees, described) if row["in_committee"]]
    scores = _scores([tree.prediction for tree in members]) if members else [0] * N_ATOMS
    unique = []
    seen = set()
    for tree in members:
        if tree.prediction not in seen:
            seen.add(tree.prediction)
            unique.append(tree.prediction)
    signature_scores = _scores(unique) if unique else scores
    query = None if not eligible else _choose(scores, eligible, rank)[0]
    signature_query = None if not eligible else _choose(signature_scores, eligible, rank)[0]

    def refit(atom):
        updated = list(counts)
        updated[atom] += 1
        refit_trees, refit_sst = catalog.refit[tuple(updated)]
        refit_winner, refit_tied, refit_objective = select_tree(refit_trees, refit_sst, lam)
        return {
            "text": refit_winner.text,
            "objective": refit_objective,
            "n_optima": len(refit_tied),
            "prediction": tuple(Fraction(num, catalog.denominator) for num in refit_winner.prediction),
            "risk": Fraction(risk_num(refit_winner.sqerr), catalog.risk_den),
        }

    # Exact bootstrap law on canonical winners.
    winners = {}
    if eligible:
        support = [atom for atom, count in enumerate(counts) if count]
        for draw in compositions(catalog.n, len(support)):
            weight = multinomial(catalog.n, draw)
            for atom, count in zip(support, draw):
                weight *= counts[atom] ** count
            full = [0] * N_ATOMS
            for atom, count in zip(support, draw):
                full[atom] = count
            draw_trees, draw_sst = catalog.by_counts[tuple(full)]
            draw_winner, _tied, _objective = select_tree(draw_trees, draw_sst, lam)
            key = (draw_winner.text, draw_winner.prediction)
            winners[key] = winners.get(key, 0) + weight
        total = catalog.n**catalog.n
        boot_scores = [0] * N_ATOMS
        totals = [0] * N_ATOMS
        squares = [0] * N_ATOMS
        for (_text, prediction), weight in winners.items():
            for atom in eligible:
                value = prediction[atom]
                totals[atom] += weight * value
                squares[atom] += weight * value * value
        boot_scores = [
            total * squares[atom] - totals[atom] ** 2 if atom in eligible else None for atom in range(N_ATOMS)
        ]
        boot_query = _choose(boot_scores, eligible, rank)[0]
    else:
        boot_scores = [None] * N_ATOMS
        boot_query = None
        total = 1
    ranked_winners = sorted(winners.items(), key=lambda item: -item[1])[:8]
    return {
        "counts": counts,
        "atoms": [
            {"index": index, "x": ATOMS[index], "y": RESPONSE[index], "count": counts[index]}
            for index in range(N_ATOMS)
        ],
        "sst": sst,
        "optimal_objective": optimal,
        "optimal_tree": winner.text,
        "n_optima": len(tied),
        "eligible": tuple(eligible),
        "trees": described,
        "structure_scores": {atom: scores[atom] for atom in eligible},
        "signature_scores": {atom: signature_scores[atom] for atom in eligible},
        "n_members": len(members),
        "n_signatures": len(unique),
        "unreal_query": query,
        "signature_query": signature_query,
        "bootstrap_query": boot_query,
        "bootstrap_scores": {atom: boot_scores[atom] for atom in eligible},
        "refit": {atom: refit(atom) for atom in eligible},
        "bootstrap_winners": [
            {
                "text": text,
                "probability": Fraction(weight, total),
                "prediction": tuple(Fraction(num, catalog.denominator) for num in prediction),
            }
            for (text, prediction), weight in ranked_winners
        ],
    }


def algebraic_risk(records, key_sqerr, p, q):
    """sum_c n!/c! prod q^c * sum_j p_j sqerr_j. Homogeneous of degree n+1 when p=q.

    key_sqerr(record) returns a tuple of n_atoms Fractions, the squared errors.
    """
    total = Fraction(0)
    n = sum(records[0]["counts"])
    for record in records:
        counts = record["counts"]
        weight = Fraction(multinomial(n, counts))
        monomial = weight
        for probability, count in zip(q, counts):
            if count:
                monomial *= Fraction(probability) ** count
        sqerr = key_sqerr(record)
        conditional = sum(Fraction(probability) * value for probability, value in zip(p, sqerr))
        total += monomial * conditional
    return total
