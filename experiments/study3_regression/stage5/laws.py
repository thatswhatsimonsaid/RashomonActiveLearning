"""Three bootstrap committee laws and the epsilon-alpha transition map.

The laws differ only in the distribution whose predictive variance is the
acquisition score. The final retrainer is always the Stage 4 ERM tie-break:
lowest objective, then fewer leaves, then structure order. Acquisition ties
break toward the smallest atom index.

Law 1, deterministic. Each bootstrap resample contributes the single
tie-broken optimal tree.

Law 2, uniform over optimal structures. Each bootstrap resample contributes
one tree drawn uniformly from the trees tied for the optimum. The acquisition
score is the variance of that mixture. This is the Stage 4
``bootstrap_mixture_index`` score.

Law 3, average-then-variance. Each resample is replaced by the average of its
optimal predictions, and the score is the variance of that average. Within-draw
disagreement is removed before the variance is computed.

The interpolated law is the mixture of the marginals,
Q_alpha = (1-alpha) Q_det + alpha Q_uniform. Its variance is the quadratic

    V_alpha = (1-alpha) V_det + alpha V_uniform
              + alpha(1-alpha) (mu_det - mu_uniform)^2.

Critical alphas are the roots of differences of these quadratics.
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt

from experiments.study3_regression.stage4.exact import (
    N_ATOMS,
    _choose,
    _entry_groups,
    _scores,
    compositions,
    lcm_upto,
    multinomial,
    select_tree,
)

# lcm(1^2, ..., 28^2), so every within-draw second moment has an integer numerator.
SQUARE_SCALE = 1
for _k in range(1, 29):
    SQUARE_SCALE = SQUARE_SCALE // gcd(SQUARE_SCALE, _k * _k) * (_k * _k)


def _is_square(value):
    if value < 0:
        return None
    root = isqrt(value)
    return root if root * root == value else None


def _quad_sign(c0, c1, c2, point):
    """Sign of c0 + c1 t + c2 t^2 at a rational point, as an integer."""
    num = point.numerator
    den = point.denominator
    return c0 * den * den + c1 * num * den + c2 * num * num


class Bound:
    """A rational point, or an isolating interval of one quadratic root."""

    def __init__(self, lo, hi, coeffs):
        self.lo = lo
        self.hi = hi
        self.coeffs = coeffs

    @classmethod
    def exact(cls, point):
        return cls(point, point, None)

    def refine(self, width=Fraction(1, 2**48)):
        if self.coeffs is None or self.hi - self.lo <= width:
            return
        c0, c1, c2 = self.coeffs
        left_sign = _quad_sign(c0, c1, c2, self.lo)
        guard = 0
        while self.hi - self.lo > width and guard < 80:
            guard += 1
            mid = (self.lo + self.hi) / 2
            mid_sign = _quad_sign(c0, c1, c2, mid)
            if mid_sign == 0:
                self.lo = mid
                self.hi = mid
                self.coeffs = None
                return
            if (left_sign > 0) != (mid_sign > 0):
                self.hi = mid
            else:
                self.lo = mid
                left_sign = mid_sign
        if guard >= 80 and self.hi != self.lo:
            raise RuntimeError("quadratic root did not isolate")


def _resultant(left, right):
    """Resultant of two quadratics. Zero iff they share a root."""
    a2, a1, a0 = left
    b2, b1, b0 = right
    return (a2 * b0 - a0 * b2) ** 2 - (a2 * b1 - a1 * b2) * (a1 * b0 - a0 * b1)


def _cmp_bound(left, right):
    left.refine()
    right.refine()
    if left.hi <= right.lo:
        return -1
    if right.hi <= left.lo:
        return 1
    if left.lo == left.hi and right.lo == right.hi and left.lo == right.lo:
        return 0
    if left.coeffs is not None and right.coeffs is not None and _resultant(left.coeffs, right.coeffs) == 0:
        return 0
    left.refine(Fraction(1, 2**80))
    right.refine(Fraction(1, 2**80))
    if left.hi <= right.lo:
        return -1
    if right.hi <= left.lo:
        return 1
    if left.lo == left.hi and left.lo == right.lo == right.hi:
        return 0
    raise RuntimeError("two distinct quadratic roots did not separate")


def _unit_roots(c0, c1, c2):
    """Roots in (0, 1) of c0 + c1 t + c2 t^2. Exact rationals when they are."""
    if c0 == 0 and c1 == 0 and c2 == 0:
        return []
    if c2 == 0:
        if c1 == 0:
            return []
        root = Fraction(-c0, c1)
        return [Bound.exact(root)] if 0 < root < 1 else []
    disc = c1 * c1 - 4 * c2 * c0
    if disc < 0:
        return []
    square = _is_square(disc)
    if square is not None:
        found = []
        for sign in (-1, 1):
            root = Fraction(-c1 + sign * square, 2 * c2)
            if 0 < root < 1:
                found.append(Bound.exact(root))
        return found
    found = []
    points = [Fraction(0), Fraction(1)]
    vertex = Fraction(-c1, 2 * c2)
    if 0 < vertex < 1:
        points.append(vertex)
    points = sorted(set(points))
    for left, right in zip(points, points[1:]):
        left_sign = _quad_sign(c0, c1, c2, left)
        right_sign = _quad_sign(c0, c1, c2, right)
        if left_sign == 0 or right_sign == 0 or (left_sign > 0) == (right_sign > 0):
            continue
        found.append(Bound(left, right, (c0, c1, c2)))
    return found


def _score_numerator(sd, su, d2, alpha):
    """Integer numerator of V_alpha, comparable across atoms at this alpha."""
    num = alpha.numerator
    den = alpha.denominator
    return (den - num) * den * sd + num * den * su + num * (den - num) * d2


def _query_at(pack, alpha, rank):
    best_atom = None
    best_score = None
    for atom in pack["eligible"]:
        score = _score_numerator(pack["sd"][atom], pack["su"][atom], pack["d2"][atom], alpha)
        if best_score is None or score > best_score or (score == best_score and rank[atom] < rank[best_atom]):
            best_score = score
            best_atom = atom
    return best_atom


def _pair_roots(pack):
    """Quadratic crossings of V_alpha between eligible atoms, as isolating bounds."""
    roots = []
    eligible = pack["eligible"]
    for i, left in enumerate(eligible):
        for right in eligible[i + 1 :]:
            c0 = pack["sd"][left] - pack["sd"][right]
            c1 = (pack["su"][left] - pack["sd"][left] + pack["d2"][left]) - (
                pack["su"][right] - pack["sd"][right] + pack["d2"][right]
            )
            c2 = -(pack["d2"][left] - pack["d2"][right])
            roots.extend(_unit_roots(c0, c1, c2))
    return roots


def state_transitions(pack, rank, width=Fraction(1, 2**30)):
    """Certified query intervals for one count state.

    Each returned piece is constant on [lo, hi). A positive ``shell`` is an
    enclosure of a quadratic root; the query is certified on either side of it.
    """
    shells = []
    for root in _pair_roots(pack):
        root.refine(width)
        shells.append((root.lo, root.hi))
    shells.sort()
    merged = []
    for lo, hi in shells:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    pieces = []
    cursor = Fraction(0)
    for lo, hi in merged:
        if cursor < lo:
            probe = (cursor + lo) / 2
            pieces.append({"lo": cursor, "hi": lo, "query": _query_at(pack, probe, rank), "shell": Fraction(0)})
        if lo < hi:
            pieces.append({"lo": lo, "hi": hi, "query": None, "shell": hi - lo})
        elif lo == hi:
            # Exact rational root. The piece to the right starts here.
            pass
        cursor = max(cursor, hi)
    if cursor < 1 or not pieces:
        probe = Fraction(1) if cursor >= 1 else (cursor + 1) / 2
        if cursor < 1:
            pieces.append({"lo": cursor, "hi": Fraction(1), "query": _query_at(pack, probe, rank), "shell": Fraction(0)})
    compact = []
    for piece in pieces:
        if compact and compact[-1]["query"] == piece["query"] and compact[-1]["hi"] == piece["lo"] and piece["query"] is not None:
            compact[-1]["hi"] = piece["hi"]
        else:
            compact.append(piece)
    # A shell whose neighbors share a query does not change the acquisition.
    filled = []
    for index, piece in enumerate(compact):
        if piece["query"] is not None or not filled or index + 1 >= len(compact):
            filled.append(piece)
            continue
        left = filled[-1]["query"]
        right = compact[index + 1]["query"]
        if left is not None and left == right and filled[-1]["hi"] == piece["lo"]:
            filled[-1]["hi"] = piece["hi"]
        else:
            filled.append(piece)
    return filled


def _between_within(weight, optima, atom, scale):
    """Integer contribution of one draw to E[within] and to the mean's moments.

    Predictions are integers over the catalog denominator. ``scale`` is divisible
    by k^2.
    """
    k = len(optima)
    total = 0
    squares = 0
    for prediction in optima:
        value = prediction[atom]
        total += value
        squares += value * value
    within = weight * (scale // (k * k)) * (k * squares - total * total)
    mean_sum = weight * (scale // k) * total
    mean_square = weight * (scale // (k * k)) * total * total
    return within, mean_sum, mean_square


def audit(catalog, lam, rank=None):
    """One lambda. Exact risks of the three laws, and the alpha step function."""
    lam = Fraction(lam)
    n = catalog.n
    rank = tuple(range(N_ATOMS)) if rank is None else rank
    den = catalog.denominator
    level = lcm_upto(28)
    population = N_ATOMS**n
    risk_scale = population * N_ATOMS * den * den

    winner_pred = {}
    optima_pred = {}
    for counts, (trees, sst) in catalog.by_counts.items():
        winner, tied, _objective = select_tree(trees, sst, lam)
        winner_pred[counts] = winner.prediction
        optima_pred[counts] = tuple(tree.prediction for tree in tied)

    refit_risk = {}

    def risk_of(counts, atom):
        key = (counts, atom)
        if key not in refit_risk:
            updated = list(counts)
            updated[atom] += 1
            trees, sst = catalog.refit[tuple(updated)]
            chosen, _tied, _objective = select_tree(trees, sst, lam)
            refit_risk[key] = sum(chosen.sqerr)
        return refit_risk[key]

    records = []
    tie_weight = 0
    tie_all_extra = 0
    total_weight = 0
    identity_failures = 0
    unreal_events = []  # (epsilon, mass * delta_risk_num)
    passive_acc = Fraction(0)
    base_risk = {"det": 0, "uniform": 0, "average": 0, "unreal0": 0, "unreal": 0}
    within_mass = 0
    between_mass = 0
    uniform_mass = 0

    for mass, counts in zip(catalog.state_mass, catalog.states):
        trees, sst = catalog.by_counts[counts]
        groups, optimal, _gap = _entry_groups(trees, sst, lam)
        eligible = [atom for atom, count in enumerate(counts) if count == 0]
        if not eligible:
            _winner, tied, _objective = select_tree(trees, sst, lam)
            value = sum(_winner.sqerr)
            for name in base_risk:
                base_risk[name] += mass * value
            passive_acc += Fraction(mass, population) * Fraction(value, N_ATOMS * den * den)
            extra_tied = _bootstrap_tie_weight(counts, optima_pred, n)
            tie_all_extra += mass * extra_tied
            records.append(
                {
                    "counts": counts,
                    "mass": mass,
                    "eligible": (),
                    "pieces": (),
                    "constant_risk": value,
                }
            )
            continue

        s1_det = [0] * N_ATOMS
        s2_det = [0] * N_ATOMS
        s1_uni = [0] * N_ATOMS
        s2_uni = [0] * N_ATOMS
        within_acc = [0] * N_ATOMS
        mean_sum = [0] * N_ATOMS
        mean_square = [0] * N_ATOMS
        seen = 0
        support = [atom for atom in range(N_ATOMS) if counts[atom]]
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
            seen += weight
            if len(optima) > 1:
                tie_weight += mass * weight
            k = len(optima)
            for atom in eligible:
                value = prediction[atom]
                s1_det[atom] += weight * value
                s2_det[atom] += weight * value * value
                share = level // k
                for opt_prediction in optima:
                    opt_value = opt_prediction[atom]
                    s1_uni[atom] += weight * share * opt_value
                    s2_uni[atom] += weight * share * opt_value * opt_value
                within, msum, msquare = _between_within(weight, optima, atom, SQUARE_SCALE)
                within_acc[atom] += within
                mean_sum[atom] += msum
                mean_square[atom] += msquare
        if seen != n**n:
            raise RuntimeError(f"bootstrap weights sum to {seen}, expected {n**n}")
        total_weight += mass * seen

        w = n**n
        sd = [0] * N_ATOMS
        su = [0] * N_ATOMS
        d2 = [0] * N_ATOMS
        for atom in eligible:
            sd[atom] = (w * s2_det[atom] - s1_det[atom] ** 2) * level * level
            su[atom] = (w * level) * s2_uni[atom] - s1_uni[atom] ** 2
            d2[atom] = (s1_det[atom] * level - s1_uni[atom]) ** 2
            # Law of total variance, checked in variance units.
            v_uni = Fraction(su[atom], (w * level) ** 2 * den * den)
            v_within = Fraction(within_acc[atom], w * SQUARE_SCALE * den * den)
            v_between = Fraction(
                (w * SQUARE_SCALE) * mean_square[atom] - mean_sum[atom] ** 2,
                (w * SQUARE_SCALE) ** 2 * den * den,
            )
            if v_uni != v_within + v_between:
                identity_failures += 1
            within_mass += mass * v_within
            between_mass += mass * v_between
            uniform_mass += mass * v_uni
            # Direct mixture at alpha = 1/2 equals the quadratic.
            direct_s1 = s1_det[atom] * level + s1_uni[atom]
            # alpha = 1/2 puts equal weight on the two laws.
            direct_v = Fraction(
                (2 * w * level) * (s2_det[atom] * level + s2_uni[atom]) - direct_s1**2,
                (2 * w * level) ** 2 * den * den,
            )
            quad_num = 2 * sd[atom] + 2 * su[atom] + d2[atom]
            quad_v = Fraction(quad_num, 4 * (w * level) ** 2 * den * den)
            if direct_v != quad_v:
                identity_failures += 1

        pack = {"eligible": eligible, "sd": sd, "su": su, "d2": d2}
        det_query = _query_at(pack, Fraction(0), rank)
        uni_query = _query_at(pack, Fraction(1), rank)
        # Law 3 score: variance of the averaged prediction. Same index tie-break.
        avg_scores = []
        for atom in range(N_ATOMS):
            if atom not in eligible:
                avg_scores.append(None)
            else:
                avg_scores.append((w * SQUARE_SCALE) * mean_square[atom] - mean_sum[atom] ** 2)
        avg_query = _choose(avg_scores, eligible, rank)[0]
        risks = {atom: risk_of(counts, atom) for atom in eligible}
        det_risk = risks[det_query]
        uni_risk = risks[uni_query]
        avg_risk = risks[avg_query]
        base_risk["det"] += mass * det_risk
        base_risk["uniform"] += mass * uni_risk
        base_risk["average"] += mass * avg_risk
        passive_value = Fraction(sum(risks.values()), len(eligible))
        passive_acc += Fraction(mass, population) * Fraction(sum(risks.values()), len(eligible) * N_ATOMS * den * den)

        # UNREAL step in epsilon. Trees enter at exact tolerances.
        ordered = sorted(groups)
        members = []
        previous = None
        current_query = None
        for epsilon in ordered:
            members.extend(groups[epsilon])
            scores = _scores([tree.prediction for tree in members])
            current_query = _choose(scores, eligible, rank)[0]
            value = risks[current_query]
            if previous is None:
                base_risk["unreal0"] += mass * value
                previous = value
                previous_eps_query = current_query
            elif value != previous:
                unreal_events.append((epsilon, mass * (value - previous)))
                previous = value
        # Risk at epsilon 1 is the last query whose entry is <= 1.
        active = None
        members = []
        for epsilon in ordered:
            members.extend(groups[epsilon])
            if epsilon <= 1:
                scores = _scores([tree.prediction for tree in members])
                active = _choose(scores, eligible, rank)[0]
        base_risk["unreal"] += mass * risks[active]

        records.append(
            {
                "counts": counts,
                "mass": mass,
                "eligible": tuple(eligible),
                "det_query": det_query,
                "uni_query": uni_query,
                "avg_query": avg_query,
                "risks": risks,
                "det_risk": det_risk,
                "uni_risk": uni_risk,
                "avg_risk": avg_risk,
                "passive": passive_value,
                "unreal_at_1": risks[active],
                "sd": sd,
                "su": su,
                "d2": d2,
            }
        )

    if identity_failures:
        raise RuntimeError(f"variance identity failed on {identity_failures} comparisons")

    def finish(numerator):
        return Fraction(numerator, risk_scale)

    risks_out = {
        "deterministic": finish(base_risk["det"]),
        "uniform": finish(base_risk["uniform"]),
        "average": finish(base_risk["average"]),
        "passive": passive_acc,
        "unreal_at_0": finish(base_risk["unreal0"]),
        "unreal_at_1": finish(base_risk["unreal"]),
    }
    # Rebuild the epsilon step from events.
    unreal_pieces = _step_from_events(base_risk["unreal0"], unreal_events, risk_scale)
    return {
        "lambda": lam,
        "risks": risks_out,
        "tie_probability": Fraction(tie_weight, total_weight),
        "tie_probability_all_datasets": Fraction(tie_weight + tie_all_extra, population * (n**n)),
        "within_share": Fraction(0) if uniform_mass == 0 else within_mass / uniform_mass,
        "unreal_pieces": unreal_pieces,
        "records": records,
        "risk_scale": risk_scale,
        "population": population,
    }


def _step_from_events(base_num, events, scale):
    ordered = {}
    for epsilon, delta in events:
        ordered[epsilon] = ordered.get(epsilon, 0) + delta
    pieces = []
    current = base_num
    points = [Fraction(0)] + sorted(ordered)
    for index, left in enumerate(points):
        right = points[index + 1] if index + 1 < len(points) else None
        pieces.append({"lo": left, "hi": right, "risk": Fraction(current, scale)})
        if right is not None:
            current += ordered[right]
    return pieces


def alpha_risk_steps(records, scale, width=Fraction(1, 2**20)):
    """Certified step function of the unconditional Q_alpha risk on (0, 1).

    Pieces with a risk are exact on [lo, hi). A shell encloses one or more
    query transitions, and ``low`` / ``high`` bound the risk inside it. The
    values at alpha = 0 and alpha = 1 are the index tie-break; they are not
    inferred from the interior limit.
    """
    rank = tuple(range(N_ATOMS))
    numerator = 0
    point_deltas = []
    shells = []
    for record in records:
        if not record["eligible"]:
            numerator += record["mass"] * record["constant_risk"]
            continue
        risks = record["risks"]
        mass = record["mass"]
        pieces = state_transitions(record, rank, width)
        queries = [piece for piece in pieces if piece["query"] is not None]
        if not queries:
            raise RuntimeError("state has no certified query interval")
        # Contribution on the far left of this state. A leading shell is bounded
        # separately and is not included in ``numerator``.
        if pieces[0]["query"] is not None:
            numerator += mass * risks[pieces[0]["query"]]
        previous = pieces[0]["query"]
        for index, piece in enumerate(pieces):
            if piece["query"] is None:
                if piece["hi"] <= piece["lo"]:
                    continue
                left = pieces[index - 1]["query"] if index else None
                right = pieces[index + 1]["query"] if index + 1 < len(pieces) else None
                if left is None and right is None:
                    raise RuntimeError("shell has no neighboring query")
                least = min(risks.values())
                most = max(risks.values())
                if left is None:
                    low = mass * least
                    high = mass * most
                    delta = mass * risks[right]
                else:
                    low = mass * (least - risks[left])
                    high = mass * (most - risks[left])
                    delta = 0 if right is None or right == left else mass * (risks[right] - risks[left])
                shells.append({"lo": piece["lo"], "hi": piece["hi"], "low": low, "high": high, "delta": delta})
                previous = None
                continue
            if previous is not None and piece["query"] != previous:
                point_deltas.append((piece["lo"], mass * (risks[piece["query"]] - risks[previous])))
            previous = piece["query"]
    return _cluster_alpha(numerator, point_deltas, shells, scale)


def _cluster_alpha(numerator, point_deltas, shells, scale):
    """Exact risk between shells, and a bound on each overlap cluster."""
    points = sorted(point_deltas)
    shells = sorted(shells, key=lambda item: (item["lo"], item["hi"]))
    pieces = []
    current = numerator
    cursor = Fraction(0)
    point_index = 0
    shell_index = 0
    while cursor < 1:
        next_point = points[point_index][0] if point_index < len(points) else Fraction(1)
        next_shell = shells[shell_index]["lo"] if shell_index < len(shells) else Fraction(1)
        if next_point < next_shell:
            if cursor < next_point:
                pieces.append({"lo": cursor, "hi": next_point, "risk": Fraction(current, scale), "shell": False})
            current += points[point_index][1]
            cursor = next_point
            point_index += 1
            continue
        if shell_index >= len(shells):
            break
        cluster = []
        cluster_hi = shells[shell_index]["hi"]
        while shell_index < len(shells) and shells[shell_index]["lo"] <= cluster_hi:
            cluster.append(shells[shell_index])
            cluster_hi = max(cluster_hi, shells[shell_index]["hi"])
            shell_index += 1
        if cursor < cluster[0]["lo"]:
            pieces.append({"lo": cursor, "hi": cluster[0]["lo"], "risk": Fraction(current, scale), "shell": False})
        inside = []
        while point_index < len(points) and points[point_index][0] <= cluster_hi:
            inside.append(points[point_index])
            point_index += 1
        low = current + sum(min(0, delta) for _pos, delta in inside)
        high = current + sum(max(0, delta) for _pos, delta in inside)
        for shell in cluster:
            low += shell["low"]
            high += shell["high"]
        pieces.append(
            {
                "lo": cluster[0]["lo"],
                "hi": cluster_hi,
                "risk": None,
                "low": Fraction(min(low, high), scale),
                "high": Fraction(max(low, high), scale),
                "shell": True,
            }
        )
        for shell in cluster:
            current += shell["delta"]
        for _pos, delta in inside:
            current += delta
        cursor = cluster_hi
    if cursor < 1:
        pieces.append({"lo": cursor, "hi": Fraction(1), "risk": Fraction(current, scale), "shell": False})
    return pieces


def population_at(records, alpha, scale):
    """Exact unconditional risk of Q_alpha at a rational alpha.

    The final retrainer is the tie-broken ERM. The acquisition score is V_alpha,
    with the smallest atom index breaking ties.
    """
    alpha = Fraction(alpha)
    rank = tuple(range(N_ATOMS))
    total = 0
    for record in records:
        if not record["eligible"]:
            total += record["mass"] * record["constant_risk"]
            continue
        query = _query_at(record, alpha, rank)
        total += record["mass"] * record["risks"][query]
    return Fraction(total, scale)


def risk_at_epsilon(pieces, epsilon):
    epsilon = Fraction(epsilon)
    active = pieces[0]["risk"]
    for piece in pieces:
        if piece["lo"] <= epsilon and (piece["hi"] is None or epsilon < piece["hi"]):
            active = piece["risk"]
    return active


def alpha_profile(records, scale, unreal_risk, passive_risk, bits=8, refine=20):
    """Certified alpha intervals on which ``unreal_risk`` beats Q_alpha and passive.

    The profile is exact at every dyadic point k/2^bits. Each crossing is then
    enclosed by bisection. The returned intervals are closed on the left at a
    dyadic point where the inequality holds and open at the enclosed crossing.
    """
    step = Fraction(1, 2**bits)
    grid = [population_at(records, Fraction(i, 2**bits), scale) for i in range(2**bits + 1)]
    favorable = []
    for index, risk in enumerate(grid):
        alpha = Fraction(index, 2**bits)
        favorable.append(unreal_risk < risk and unreal_risk < passive_risk)
    components = []
    index = 0
    while index <= 2**bits:
        if not favorable[index]:
            index += 1
            continue
        start = Fraction(index, 2**bits)
        while index <= 2**bits and favorable[index]:
            index += 1
        if index > 2**bits:
            components.append({"lo": start, "hi": Fraction(1), "hi_enclosed": False})
            break
        left = Fraction(index - 1, 2**bits)
        right = Fraction(index, 2**bits)
        for _ in range(refine):
            mid = (left + right) / 2
            risk = population_at(records, mid, scale)
            if unreal_risk < risk and unreal_risk < passive_risk:
                left = mid
            else:
                right = mid
        components.append({"lo": start, "hi": right, "last_favorable": left, "hi_enclosed": True})
    return {"grid_bits": bits, "components": components, "grid_favorable": favorable}


def _bootstrap_tie_weight(counts, optima_pred, n):
    """Weight of bootstrap draws whose optimum is not unique. Draws sum to n^n."""
    tied = 0
    total = 0
    support = [atom for atom in range(N_ATOMS) if counts[atom]]
    for draw in compositions(n, len(support)):
        weight = multinomial(n, draw)
        for atom, count in zip(support, draw):
            weight *= counts[atom] ** count
        if weight == 0:
            continue
        full = [0] * N_ATOMS
        for atom, count in zip(support, draw):
            full[atom] = count
        total += weight
        if len(optima_pred[tuple(full)]) > 1:
            tied += weight
    if total != n**n:
        raise RuntimeError("tie weights do not sum to n^n")
    return tied


def explain_weights(catalog, lam, counts):
    """Bootstrap winner probabilities under law 1 and law 2 for one count state.

    Law 1 puts the resample's whole weight on the tie-broken tree. Law 2 splits
    that weight uniformly across the trees tied for the optimum. Trees that are
    optimal but lose the tie-break have law-1 probability 0 and positive law-2
    probability.
    """
    from collections import defaultdict

    lam = Fraction(lam)
    counts = tuple(counts)
    n = sum(counts)
    level = lcm_upto(28)
    den = catalog.denominator
    det = defaultdict(int)
    uni = defaultdict(int)
    total = 0
    tied = 0
    eligible = [atom for atom, count in enumerate(counts) if count == 0]
    s1_det = [0] * N_ATOMS
    s2_det = [0] * N_ATOMS
    within_acc = [0] * N_ATOMS
    mean_sum = [0] * N_ATOMS
    mean_square = [0] * N_ATOMS
    support = [atom for atom, count in enumerate(counts) if count]
    for draw in compositions(n, len(support)):
        weight = multinomial(n, draw)
        for atom, count in zip(support, draw):
            weight *= counts[atom] ** count
        if weight == 0:
            continue
        full = [0] * N_ATOMS
        for atom, count in zip(support, draw):
            full[atom] = count
        trees, sst = catalog.by_counts[tuple(full)]
        _winner, optima, _objective = select_tree(trees, sst, lam)
        total += weight
        if len(optima) > 1:
            tied += weight
        det[optima[0].text] += weight
        share = level // len(optima)
        for tree in optima:
            uni[tree.text] += weight * share
        for atom in eligible:
            value = optima[0].prediction[atom]
            s1_det[atom] += weight * value
            s2_det[atom] += weight * value * value
            within, msum, msquare = _between_within(
                weight, [tree.prediction for tree in optima], atom, SQUARE_SCALE
            )
            within_acc[atom] += within
            mean_sum[atom] += msum
            mean_square[atom] += msquare
    if total != n**n:
        raise RuntimeError("explain weights do not sum to n^n")
    variance = {}
    for atom in eligible:
        variance[atom] = {
            "deterministic": Fraction(total * s2_det[atom] - s1_det[atom] ** 2, total**2 * den**2),
            "within": Fraction(within_acc[atom], total * SQUARE_SCALE * den**2),
            "between": Fraction(
                (total * SQUARE_SCALE) * mean_square[atom] - mean_sum[atom] ** 2,
                (total * SQUARE_SCALE) ** 2 * den**2,
            ),
        }
        variance[atom]["uniform"] = variance[atom]["within"] + variance[atom]["between"]
    missed = sorted(set(uni) - set(det))
    return {
        "tie_draw_probability": Fraction(tied, total),
        "deterministic": {text: Fraction(weight, total) for text, weight in det.items()},
        "uniform": {text: Fraction(weight, total * level) for text, weight in uni.items()},
        "structures_only_in_uniform": missed,
        "variance": variance,
    }


def regime_key(counts):
    groups = ((0, 1), (2, 3), (4, 6), (5, 7))
    return tuple(1 if sum(counts[index] for index in group) else 0 for group in groups)


def stratum_gaps(records, population, scale):
    """Contributions by observed-regime pattern. The pattern ignores who wins."""
    buckets = {}
    for record in records:
        if not record["eligible"]:
            continue
        key = regime_key(record["counts"])
        bucket = buckets.setdefault(
            key,
            {"mass": 0, "det": 0, "uniform": 0, "average": 0, "passive": Fraction(0)},
        )
        mass = record["mass"]
        bucket["mass"] += mass
        unreal = record["unreal_at_1"]
        bucket["det"] += mass * (record["det_risk"] - unreal)
        bucket["uniform"] += mass * (record["uni_risk"] - unreal)
        bucket["average"] += mass * (record["avg_risk"] - unreal)
        bucket["passive"] += mass * (record["passive"] - unreal)
    rows = []
    for key, bucket in sorted(buckets.items()):
        rows.append(
            {
                "regimes_present": key,
                "probability": Fraction(bucket["mass"], population),
                "gap_det": Fraction(bucket["det"], scale),
                "gap_uniform": Fraction(bucket["uniform"], scale),
                "gap_average": Fraction(bucket["average"], scale),
                "gap_passive": Fraction(bucket["passive"], scale),
            }
        )
    return rows
