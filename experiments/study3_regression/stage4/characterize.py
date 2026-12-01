"""Pattern concentration and a factored neighborhood bound for the Stage 4 cell.

This reads nothing from the saved summary. It recomputes the n=8, lambda=1/20
and lambda=1/100 index rules with the Stage 4 rational enumerator.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json

from experiments.study3_regression.stage4.exact import (
    N_ATOMS,
    Catalog,
    evaluate,
    select_tree,
)

REGIMES = ((0, 1), (2, 3), (4, 6), (5, 7))
RANKS = {"index": tuple(range(N_ATOMS))}


def regime_counts(counts):
    return tuple(sum(counts[i] for i in group) for group in REGIMES)


def atoms_seen(counts):
    return tuple(sum(counts[i] > 0 for i in group) for group in REGIMES)


def query(record, name):
    atoms = record["queries"].get(name)
    if not atoms:
        return None
    return atoms[0] if len(atoms) == 1 else tuple(atoms)


def refit_risks(catalog, counts, lam):
    out = {}
    for atom, count in enumerate(counts):
        if count:
            continue
        updated = list(counts)
        updated[atom] += 1
        trees, sst = catalog.refit[tuple(updated)]
        winner, _tied, _objective = select_tree(trees, sst, lam)
        scale = catalog.denominator * catalog.denominator
        out[atom] = sum(Fraction(value, scale) for value in winner.sqerr) / N_ATOMS
    return out


def linear_range(coeffs, radius):
    low = None
    high = None
    for up in combinations(range(N_ATOMS), 4):
        chosen = set(up)
        value = sum((radius if index in chosen else -radius) * coef for index, coef in enumerate(coeffs))
        low = value if low is None else min(low, value)
        high = value if high is None else max(high, value)
    return low, high


def factored_lower(records, radius, boot_key, unreal_key):
    """Outer bound of sum_c w(c) m(p) (g·p) on |p_i-1/8|<=r, sum p_i=1."""
    low_p = Fraction(1, N_ATOMS) - radius
    high_p = Fraction(1, N_ATOMS) + radius
    total = Fraction(0)
    for record in records:
        gap = [
            record["sqerr"][boot_key][atom] - record["sqerr"][unreal_key][atom] for atom in range(N_ATOMS)
        ]
        monomial_low = Fraction(1)
        monomial_high = Fraction(1)
        for count in record["counts"]:
            if count:
                monomial_low *= low_p**count
                monomial_high *= high_p**count
        center = sum(gap) / N_ATOMS
        shift_low, shift_high = linear_range(gap, radius)
        linear_low = center + shift_low
        linear_high = center + shift_high
        corners = (
            monomial_low * linear_low,
            monomial_low * linear_high,
            monomial_high * linear_low,
            monomial_high * linear_high,
        )
        total += record["mass"] * min(corners)
    return total


def main():
    catalog = Catalog(8)
    lam = Fraction(1, 20)
    primary = evaluate(catalog, lam, RANKS)
    small = evaluate(catalog, Fraction(1, 100), RANKS)
    population = N_ATOMS**8
    scale = Fraction(population, primary["denominator"])
    records = primary["records"]

    def gap(record, other):
        return (record["packed"][other] - record["packed"]["unreal_index"]) * scale

    def contrib(record, other):
        return record["mass"] * gap(record, other) / population

    net_b = sum(contrib(row, "bootstrap_index") for row in records)
    net_p = sum(contrib(row, "passive") for row in records)
    pos_b = sum(contrib(row, "bootstrap_index") for row in records if gap(row, "bootstrap_index") > 0)
    pos_p = sum(contrib(row, "passive") for row in records if gap(row, "passive") > 0)

    ranked_b = sorted(records, key=lambda row: contrib(row, "bootstrap_index"), reverse=True)
    ranked_p = sorted(records, key=lambda row: contrib(row, "passive"), reverse=True)

    def concentration(ranked, other, target):
        running = Fraction(0)
        out = {"positive_states": sum(gap(row, other) > 0 for row in records)}
        for count, row in enumerate(ranked, start=1):
            value = contrib(row, other)
            if value <= 0:
                break
            running += value
            if "half" not in out and running >= target / 2:
                out["half"] = count
            if "nine_tenths" not in out and running >= target * 9 / 10:
                out["nine_tenths"] = count
        return out

    patterns = {
        "missing_regime": lambda row: any(value == 0 for value in regime_counts(row["counts"])),
        "all_four_regimes": lambda row: all(value > 0 for value in regime_counts(row["counts"])),
        "one_atom_in_every_regime": lambda row: atoms_seen(row["counts"]) == (1, 1, 1, 1),
        "missing_response_1": lambda row: regime_counts(row["counts"])[2] == 0,
        "missing_response_4": lambda row: regime_counts(row["counts"])[3] == 0,
        "missing_response_neg3": lambda row: regime_counts(row["counts"])[0] == 0,
        "missing_response_neg1": lambda row: regime_counts(row["counts"])[1] == 0,
        "query_differs": lambda row: query(row, "unreal_index") != query(row, "bootstrap_index")
        and query(row, "unreal_index") is not None,
        "same_query": lambda row: query(row, "unreal_index") == query(row, "bootstrap_index")
        and query(row, "unreal_index") is not None,
        "no_eligible": lambda row: query(row, "unreal_index") is None,
    }

    pattern_rows = {}
    for name, predicate in patterns.items():
        chosen = [row for row in records if predicate(row)]
        mass = sum(row["mass"] for row in chosen)
        pattern_rows[name] = {
            "probability": f"{Fraction(mass, population)}",
            "contribution_bootstrap": f"{sum(contrib(row, 'bootstrap_index') for row in chosen)}",
            "contribution_passive": f"{sum(contrib(row, 'passive') for row in chosen)}",
            "n_states": len(chosen),
        }

    # Query-pair contributions, only pairs with nonzero bootstrap contribution.
    pairs = defaultdict(lambda: [0, Fraction(0), Fraction(0)])
    unreal_better_atom = 0
    unreal_worse_atom = 0
    unreal_tie_atom = 0
    mass_disagree = 0
    for row in records:
        uq = query(row, "unreal_index")
        bq = query(row, "bootstrap_index")
        if uq is None:
            continue
        key = (uq, bq)
        pairs[key][0] += row["mass"]
        pairs[key][1] += contrib(row, "bootstrap_index")
        pairs[key][2] += contrib(row, "passive")
        if uq != bq:
            risks = refit_risks(catalog, row["counts"], lam)
            mass_disagree += row["mass"]
            if risks[uq] < risks[bq]:
                unreal_better_atom += row["mass"]
            elif risks[uq] > risks[bq]:
                unreal_worse_atom += row["mass"]
            else:
                unreal_tie_atom += row["mass"]

    pair_rows = []
    for (uq, bq), (mass, cb, cp) in pairs.items():
        pair_rows.append(
            {
                "unreal": uq,
                "bootstrap": bq,
                "probability": f"{Fraction(mass, population)}",
                "contribution_bootstrap": f"{cb}",
                "contribution_passive": f"{cp}",
            }
        )
    pair_rows.sort(key=lambda row: Fraction(row["contribution_bootstrap"]), reverse=True)

    # Lambda 0.01 versus 0.05: where the epsilon-1 UNREAL query changes.
    other = {row["counts"]: row for row in small["records"]}
    changed = same = 0
    changed_mass = same_mass = 0
    gap_change_on_changed = Fraction(0)
    gap_change_on_same = Fraction(0)
    for row in records:
        alt = other[row["counts"]]
        uq = query(row, "unreal_index")
        uq_alt = query(alt, "unreal_index")
        # gap at each lambda, using that lambda's own denominator
        scale_alt = Fraction(population, small["denominator"])
        gap_now = (row["packed"]["bootstrap_index"] - row["packed"]["unreal_index"]) * scale
        gap_alt = (alt["packed"]["bootstrap_index"] - alt["packed"]["unreal_index"]) * scale_alt
        if uq != uq_alt:
            changed += 1
            changed_mass += row["mass"]
            gap_change_on_changed += row["mass"] * (gap_now - gap_alt) / population
        else:
            same += 1
            same_mass += row["mass"]
            gap_change_on_same += row["mass"] * (gap_now - gap_alt) / population

    radii = {}
    for radius in (Fraction(1, 1024), Fraction(1, 512), Fraction(1, 256), Fraction(1, 128), Fraction(1, 64)):
        lower_b = factored_lower(records, radius, "bootstrap_index", "unreal_index")
        lower_p = factored_lower(records, radius, "passive", "unreal_index")
        radii[f"{radius}"] = {
            "lower_bootstrap": f"{lower_b}",
            "lower_passive": f"{lower_p}",
            "certified": lower_b > 0 and lower_p > 0,
        }
        print("radius", radius, lower_b > 0, lower_p > 0, float(lower_b), float(lower_p), flush=True)

    payload = {
        "net_bootstrap": f"{net_b}",
        "net_passive": f"{net_p}",
        "positive_bootstrap": f"{pos_b}",
        "positive_passive": f"{pos_p}",
        "concentration_bootstrap": concentration(ranked_b, "bootstrap_index", pos_b),
        "concentration_passive": concentration(ranked_p, "passive", pos_p),
        "patterns": pattern_rows,
        "top_query_pairs": pair_rows[:12],
        "bottom_query_pairs": list(reversed(pair_rows[-6:])),
        "disagree_probability": f"{Fraction(mass_disagree, population)}",
        "disagree_unreal_lower_risk": f"{Fraction(unreal_better_atom, population)}",
        "disagree_unreal_higher_risk": f"{Fraction(unreal_worse_atom, population)}",
        "disagree_equal_risk": f"{Fraction(unreal_tie_atom, population)}",
        "lambda_query_change": {
            "states_changed": changed,
            "states_same": same,
            "probability_changed": f"{Fraction(changed_mass, population)}",
            "probability_same": f"{Fraction(same_mass, population)}",
            "bootstrap_gap_change_on_changed_queries": f"{gap_change_on_changed}",
            "bootstrap_gap_change_on_same_query": f"{gap_change_on_same}",
        },
        "mixture_bootstrap": f"{primary['constants']['bootstrap_mixture_index']}",
        "factored_box": radii,
    }
    print(json.dumps(payload, indent=2))
    path = "experiments/study3_regression/stage4/output/stage4_patterns.json"
    with open(path, "w") as handle:
        json.dump(payload, handle)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
