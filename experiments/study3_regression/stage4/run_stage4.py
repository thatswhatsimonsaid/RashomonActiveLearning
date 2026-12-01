"""Exact Stage 4 analysis for Design B, n = 8.

The run uses rational arithmetic. It does not call PySORTD and it does not
modify Stage 2 or Stage 3 outputs.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.study3_regression.stage4.exact import (
    ATOMS,
    N_ATOMS,
    REGIMES,
    RESPONSE,
    Catalog,
    algebraic_risk,
    evaluate,
    favorable_components,
    length_inside_unit,
    risk_at,
    select_tree,
    state_snapshot,
    structure_text,
)

OUTPUT = Path(__file__).resolve().parent / "output"
LAMBDAS = {
    "0.01": Fraction(1, 100),
    "0.04": Fraction(1, 25),
    "0.05": Fraction(1, 20),
    "0.06": Fraction(3, 50),
}
RANKS = {
    "index": (0, 1, 2, 3, 4, 5, 6, 7),
    "reverse": (7, 6, 5, 4, 3, 2, 1, 0),
    "bitrev": (0, 4, 2, 6, 1, 5, 3, 7),
    "x2": (0, 2, 4, 6, 1, 3, 5, 7),
}
TRUE_TREE = "[0 [1 leaf | leaf] | [2 leaf | leaf]]"
RULES = ("index", "reverse", "bitrev", "x2", "uniform", "signature_index")


def frac(value):
    if value is None:
        return None
    if not isinstance(value, Fraction):
        value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"


def dec(value, digits=12):
    if value is None:
        return None
    return f"{float(value):.{digits}f}"


def both_mask(piece, boot, passive):
    return piece["risk"] < boot and piece["risk"] < passive


def components_versus(pieces, baseline):
    raw, merged = favorable_components(pieces, baseline)
    return raw, merged


def simultaneous(pieces, boot, passive):
    raw = []
    for piece in pieces:
        adv_b = boot - piece["risk"]
        adv_p = passive - piece["risk"]
        raw.append(
            {
                "lo": piece["lo"],
                "hi": piece["hi"],
                "risk": piece["risk"],
                "advantage_bootstrap": adv_b,
                "advantage_passive": adv_p,
                "favorable": adv_b > 0 and adv_p > 0,
                "joint": min(adv_b, adv_p),
            }
        )
    merged = []
    for piece in raw:
        if not piece["favorable"]:
            continue
        if merged and merged[-1]["hi"] == piece["lo"]:
            cell = merged[-1]
            cell["hi"] = piece["hi"]
            cell["n_pieces"] += 1
            cell["min_joint"] = min(cell["min_joint"], piece["joint"])
            cell["max_joint"] = max(cell["max_joint"], piece["joint"])
        else:
            merged.append(
                {
                    "lo": piece["lo"],
                    "hi": piece["hi"],
                    "n_pieces": 1,
                    "min_joint": piece["joint"],
                    "max_joint": piece["joint"],
                }
            )
    return raw, merged


def summarize_components(merged):
    unit = []
    diagnostic = []
    total_unit = Fraction(0)
    longest = Fraction(0)
    longest_desc = None
    for component in merged:
        length_all = None if component["hi"] is None else component["hi"] - component["lo"]
        inside = length_inside_unit(component)
        row = {
            "lo": frac(component["lo"]),
            "hi": None if component["hi"] is None else frac(component["hi"]),
            "lo_float": float(component["lo"]),
            "hi_float": None if component["hi"] is None else float(component["hi"]),
            "n_pieces": component.get("n_pieces", len(component.get("pieces", []))),
            "length": None if length_all is None else frac(length_all),
            "length_in_unit": frac(inside),
            "min_advantage": frac(component.get("min_joint", component.get("min_advantage"))),
            "max_advantage": frac(component.get("max_joint", component.get("max_advantage"))),
        }
        if inside > 0 or (component["lo"] < 1 and component["hi"] is None):
            unit.append(row)
            total_unit += inside
        if component["lo"] >= 1 or (component["hi"] is None and component["lo"] >= 1):
            diagnostic.append(row)
        elif component["hi"] is None or component["hi"] > 1:
            if component["lo"] >= 1:
                diagnostic.append(row)
        span = length_all if length_all is not None else None
        if span is not None and span > longest:
            longest = span
            longest_desc = row
        if span is None:
            longest_desc = row
            longest = None
    return {
        "n_components": len(merged),
        "n_intersecting_unit": len(unit),
        "total_length_in_unit": frac(total_unit),
        "earliest": None if not merged else frac(merged[0]["lo"]),
        "longest_finite": None if longest is None else frac(longest),
        "terminal_unbounded": any(component["hi"] is None for component in merged),
        "unit_components": unit,
        "diagnostic_components": diagnostic[:12],
    }


def decomposition(records, unreal_key, other_key, population):
    positive = Fraction(0)
    negative = Fraction(0)
    mass_favor = 0
    mass_against = 0
    mass_tie = 0
    ranked = []
    for record in records:
        gap = record["packed"][other_key] - record["packed"][unreal_key]
        weighted = record["mass"] * gap
        if gap > 0:
            positive += weighted
            mass_favor += record["mass"]
        elif gap < 0:
            negative += weighted
            mass_against += record["mass"]
        else:
            mass_tie += record["mass"]
        ranked.append((weighted, gap, record))
    ranked.sort(key=lambda item: item[0])
    return {
        "positive_contribution": Fraction(positive, population),
        "negative_contribution": Fraction(negative, population),
        "mass_favor": mass_favor,
        "mass_against": mass_against,
        "mass_tie": mass_tie,
        "low": ranked[:8],
        "high": ranked[-8:],
    }


def regime_status(counts):
    return tuple((counts[left] > 0) + (counts[right] > 0) for left, right in REGIMES)


def committee_at(record, epsilon=1):
    size = signatures = 0
    for entry, members, sigs in record.get("committee_at_one", ()):
        if entry <= epsilon:
            size, signatures = members, sigs
    return size, signatures


def event_report(records, predicate, population, boot_key, passive_key, unreal_key):
    def accumulate(selected):
        mass = 0
        sum_b = 0
        sum_p = 0
        min_b = None
        min_p = None
        max_dis_b = 0
        max_dis_p = 0
        sum_dis_b = 0
        sum_dis_p = 0
        for record in selected:
            mass += record["mass"]
            gap_b = record["packed"][boot_key] - record["packed"][unreal_key]
            gap_p = record["packed"][passive_key] - record["packed"][unreal_key]
            sum_b += record["mass"] * gap_b
            sum_p += record["mass"] * gap_p
            min_b = gap_b if min_b is None else min(min_b, gap_b)
            min_p = gap_p if min_p is None else min(min_p, gap_p)
            sum_dis_b += record["mass"] * max(-gap_b, 0)
            sum_dis_p += record["mass"] * max(-gap_p, 0)
            max_dis_b = max(max_dis_b, max(-gap_b, 0))
            max_dis_p = max(max_dis_p, max(-gap_p, 0))
        return mass, sum_b, sum_p, min_b, min_p, sum_dis_b, sum_dis_p, max_dis_b, max_dis_p

    inside = [record for record in records if predicate(record)]
    outside = [record for record in records if not predicate(record)]
    mass, sum_b, sum_p, min_b, min_p, _sdb, _sdp, _mdb, _mdp = accumulate(inside)
    out_mass, _ob, _op, _mnb, _mnp, sum_dis_b, sum_dis_p, max_dis_b, max_dis_p = accumulate(outside)
    if mass == 0 or out_mass == 0:
        return {"probability": frac(Fraction(mass, population)), "defined": False}
    scale = population  # packed gap / scale is a risk gap; mass/population is a probability
    # Conditional expected risk gap = (sum mass*packed_gap / mass) / (risk_den*tie_den)
    # risk_den*tie_den = full denominator / 8^n = full denominator / population.
    # packed_gap / (denom/population) = packed_gap * population / denom.
    # We pass risk numbers back as Fractions of the risk by dividing by (denom/population).
    # The caller multiplies. Here store the ratio of integer gaps and let the caller
    # convert with the known denominator.
    probability = Fraction(mass, population)
    complement = Fraction(out_mass, population)

    def cond(total, weight):
        return Fraction(total, weight)

    g_b = cond(sum_b, mass)
    g_p = cond(sum_p, mass)
    b_b = cond(sum_dis_b, out_mass)
    b_p = cond(sum_dis_p, out_mass)
    return {
        "defined": True,
        "probability": probability,
        "conditional_packed_advantage_bootstrap": g_b,
        "conditional_packed_advantage_passive": g_p,
        "outside_packed_disadvantage_bootstrap": b_b,
        "outside_packed_disadvantage_passive": b_p,
        "min_packed_bootstrap": min_b,
        "min_packed_passive": min_p,
        "max_packed_disadvantage_bootstrap": max_dis_b,
        "max_packed_disadvantage_passive": max_dis_p,
        "mean_certificate_bootstrap": probability * g_b > complement * b_b,
        "mean_certificate_passive": probability * g_p > complement * b_p,
        "worst_certificate_bootstrap": probability * min_b > complement * max_dis_b,
        "worst_certificate_passive": probability * min_p > complement * max_dis_p,
        "complement": complement,
    }


def poly_mul(left, right):
    out = [Fraction(0) for _ in range(len(left) + len(right) - 1)]
    for i, xval in enumerate(left):
        if xval == 0:
            continue
        for j, yval in enumerate(right):
            if yval:
                out[i + j] += xval * yval
    return out


def poly_power(center, sign, count):
    coeffs = [Fraction(0) for _ in range(count + 1)]
    binomial = 1
    for k in range(count + 1):
        coeffs[k] = binomial * (center ** (count - k)) * (sign**k)
        if k < count:
            binomial = binomial * (count - k) // (k + 1)
    return coeffs


def poly_value(coeffs, point):
    total = Fraction(0)
    power = Fraction(1)
    for coef in coeffs:
        total += coef * power
        power *= point
    return total


def lipschitz_radius(coeffs):
    """Largest T = k/1024 on which D(0) exceeds T times a bound on |D'|.

    The bound is sum_k k |a_k| T^{k-1}, so positivity on [0, T] is proved.
    """
    base = coeffs[0]
    if base <= 0:
        return Fraction(0)
    best = Fraction(0)
    for step in range(1, 129):
        limit = Fraction(step, 1024)
        slope = sum(k * abs(coeffs[k]) * (limit ** (k - 1)) for k in range(1, len(coeffs)))
        if base > limit * slope:
            best = limit
        else:
            break
    return best


def grid_positive_radius(coeffs):
    """Largest k/1024 at which the polynomial still evaluates positive. Not a certificate."""
    best = Fraction(0)
    for step in range(1, 129):
        limit = Fraction(step, 1024)
        if poly_value(coeffs, limit) <= 0:
            break
        best = limit
    return best


def transfer_difference(records, source, dest, boot_key, unreal_key):
    center = Fraction(1, N_ATOMS)
    degree = sum(records[0]["counts"]) + 1
    coeffs = [Fraction(0) for _ in range(degree + 1)]
    for record in records:
        counts = record["counts"]
        gap = [
            record["sqerr"][boot_key][atom] - record["sqerr"][unreal_key][atom] for atom in range(N_ATOMS)
        ]
        rest = sum(counts) - counts[source] - counts[dest]
        base = poly_mul(
            poly_power(center, -1, counts[source]),
            poly_power(center, 1, counts[dest]),
        )
        base = [term * (center**rest) * record["mass"] for term in base]
        constant = center * sum(gap)
        slope = -gap[source] + gap[dest]
        poly = poly_mul(base, [constant, slope])
        for index, term in enumerate(poly):
            coeffs[index] += term
    return coeffs


def box_lower(table, low, high):
    bound = Fraction(0)
    for exponents, coef in table.items():
        if coef == 0:
            continue
        small = Fraction(1)
        large = Fraction(1)
        for power in exponents:
            small *= low**power
            large *= high**power
        bound += coef * (small if coef > 0 else large)
    return bound


def monomial_table(records, boot_key, unreal_key):
    table = defaultdict(lambda: Fraction(0))
    for record in records:
        counts = record["counts"]
        for atom in range(N_ATOMS):
            gap = record["sqerr"][boot_key][atom] - record["sqerr"][unreal_key][atom]
            if gap == 0:
                continue
            exponents = list(counts)
            exponents[atom] += 1
            table[tuple(exponents)] += record["mass"] * gap
    return table


def public_piece(piece, boot, passive):
    return {
        "lo": frac(piece["lo"]),
        "hi": None if piece["hi"] is None else frac(piece["hi"]),
        "risk": frac(piece["risk"]),
        "advantage_bootstrap": frac(boot - piece["risk"]),
        "advantage_passive": frac(passive - piece["risk"]),
    }


def public_snapshot(snapshot):
    def tree_row(row):
        return {
            "text": row["text"],
            "leaves": row["leaves"],
            "objective": frac(row["objective"]),
            "entry": None if row["entry"] is None else frac(row["entry"]),
            "prediction": [frac(value) for value in row["prediction"]],
            "in_committee": row["in_committee"],
            "optimal": row["optimal"],
        }

    def refit_row(row):
        return {
            "text": row["text"],
            "objective": frac(row["objective"]),
            "n_optima": row["n_optima"],
            "prediction": [frac(value) for value in row["prediction"]],
            "risk": frac(row["risk"]),
        }

    return {
        "counts": list(snapshot["counts"]),
        "sst": frac(snapshot["sst"]),
        "optimal_objective": frac(snapshot["optimal_objective"]),
        "optimal_tree": snapshot["optimal_tree"],
        "n_optima": snapshot["n_optima"],
        "eligible": list(snapshot["eligible"]),
        "n_members": snapshot["n_members"],
        "n_signatures": snapshot["n_signatures"],
        "unreal_query": snapshot["unreal_query"],
        "signature_query": snapshot["signature_query"],
        "bootstrap_query": snapshot["bootstrap_query"],
        "structure_scores": {str(atom): str(score) for atom, score in snapshot["structure_scores"].items()},
        "signature_scores": {str(atom): str(score) for atom, score in snapshot["signature_scores"].items()},
        "bootstrap_scores": {str(atom): str(score) for atom, score in snapshot["bootstrap_scores"].items()},
        "trees": [tree_row(row) for row in snapshot["trees"] if row["in_committee"] or row["optimal"]],
        "refit": {str(atom): refit_row(row) for atom, row in snapshot["refit"].items()},
        "bootstrap_winners": [
            {
                "text": row["text"],
                "probability": frac(row["probability"]),
                "prediction": [frac(value) for value in row["prediction"]],
            }
            for row in snapshot["bootstrap_winners"]
        ],
    }


def plot_steps(pieces, boot, passive, path):
    xs = []
    ys = []
    for piece in pieces:
        left = float(piece["lo"])
        right = 1.0 if piece["hi"] is None or piece["hi"] > 1 else float(piece["hi"])
        if left >= 1:
            break
        xs.extend([left, right])
        ys.extend([float(piece["risk"]), float(piece["risk"])])
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].plot(xs, ys, color="C0", label="UNREAL")
    axes[0].axhline(float(boot), color="C1", linestyle="--", label="Bootstrap")
    axes[0].axhline(float(passive), color="0.35", linestyle=":", label="Passive")
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("epsilon")
    axes[0].set_ylabel("unconditional squared error")
    axes[0].set_title("Design B, n=8, lambda=0.05")
    axes[0].legend(fontsize=8)
    diff_b = [boot_value - risk for risk in ys for boot_value in (float(boot),)]
    # differences on the same x grid
    db = [float(boot) - value for value in ys]
    dp = [float(passive) - value for value in ys]
    axes[1].plot(xs, db, color="C1", label="Bootstrap − UNREAL")
    axes[1].plot(xs, dp, color="0.35", label="Passive − UNREAL")
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("epsilon")
    axes[1].set_ylabel("risk difference")
    axes[1].set_title("Positive means UNREAL is better")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    del diff_b


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    catalog = Catalog(8)
    print(f"catalog {time.perf_counter()-started:.1f}s", flush=True)
    results = {}
    for label, lam in LAMBDAS.items():
        tick = time.perf_counter()
        results[label] = evaluate(catalog, lam, RANKS, uniform_erm=False)
        print(f"lambda {label} {time.perf_counter()-tick:.1f}s", flush=True)
    tick = time.perf_counter()
    uniform_erm = evaluate(catalog, LAMBDAS["0.05"], RANKS, uniform_erm=True)
    print(f"uniform ERM {time.perf_counter()-tick:.1f}s", flush=True)

    primary = results["0.05"]
    population = N_ATOMS**8
    headline = {
        "unreal": risk_at(primary["sweeps"]["unreal_index"], 1),
        "bootstrap": primary["constants"]["bootstrap_index"],
        "passive": primary["constants"]["passive"],
        "unreal_uniform": risk_at(primary["sweeps"]["unreal_uniform"], 1),
        "bootstrap_uniform": primary["constants"]["bootstrap_uniform"],
        "unreal_reverse": risk_at(primary["sweeps"]["unreal_reverse"], 1),
        "bootstrap_reverse": primary["constants"]["bootstrap_reverse"],
        "unreal_bitrev": risk_at(primary["sweeps"]["unreal_bitrev"], 1),
        "bootstrap_bitrev": primary["constants"]["bootstrap_bitrev"],
        "unreal_x2": risk_at(primary["sweeps"]["unreal_x2"], 1),
        "bootstrap_x2": primary["constants"]["bootstrap_x2"],
        "unreal_signature": risk_at(primary["sweeps"]["unreal_signature_index"], 1),
    }
    for name, value in headline.items():
        print(f"{name} {frac(value)} {float(value):.12f}", flush=True)

    # Tie the squared-error representation back to the summed risk.
    uniform = tuple(Fraction(1, N_ATOMS) for _ in range(N_ATOMS))
    algebraic = {
        "unreal": algebraic_risk(primary["records"], lambda row: row["sqerr"]["unreal_index"], uniform, uniform),
        "bootstrap": algebraic_risk(primary["records"], lambda row: row["sqerr"]["bootstrap_index"], uniform, uniform),
        "passive": algebraic_risk(primary["records"], lambda row: row["sqerr"]["passive"], uniform, uniform),
    }
    for name in ("unreal", "bootstrap", "passive"):
        if algebraic[name] != headline[name if name != "unreal" else "unreal"]:
            raise RuntimeError(f"polynomial mismatch for {name}: {algebraic[name]} vs {headline[name]}")
    doubled = tuple(2 * value for value in uniform)
    scaled = algebraic_risk(primary["records"], lambda row: row["sqerr"]["unreal_index"], doubled, doubled)
    if scaled != algebraic["unreal"] * (2**9):
        raise RuntimeError("risk polynomial is not homogeneous of degree 9")

    boot = headline["bootstrap"]
    passive = headline["passive"]
    raw, merged = simultaneous(primary["sweeps"]["unreal_index"], boot, passive)
    index_summary = summarize_components(merged)
    index_summary["n_elementary"] = len(raw)
    index_summary["n_favorable_elementary"] = sum(piece["favorable"] for piece in raw)
    favorable_joint = [piece for piece in raw if piece["favorable"]]
    if favorable_joint:
        best = max(favorable_joint, key=lambda piece: piece["joint"])
        index_summary["largest_joint_advantage"] = frac(best["joint"])
        index_summary["largest_joint_lo"] = frac(best["lo"])
        index_summary["largest_joint_hi"] = None if best["hi"] is None else frac(best["hi"])
    print(
        "components",
        index_summary["n_components"],
        "elementary",
        index_summary["n_favorable_elementary"],
        "unit length",
        index_summary["total_length_in_unit"],
        "earliest",
        index_summary["earliest"],
        flush=True,
    )

    rule_regions = {}
    for rule in RULES:
        if rule == "uniform":
            pieces = primary["sweeps"]["unreal_uniform"]
            boot_value = primary["constants"]["bootstrap_uniform"]
            passive_value = primary["constants"]["passive"]
        elif rule == "signature_index":
            pieces = primary["sweeps"]["unreal_signature_index"]
            boot_value = primary["constants"]["bootstrap_index"]
            passive_value = primary["constants"]["passive"]
        else:
            pieces = primary["sweeps"][f"unreal_{rule}"]
            boot_value = primary["constants"][f"bootstrap_{rule}"]
            passive_value = primary["constants"]["passive"]
        _raw, rule_merged = simultaneous(pieces, boot_value, passive_value)
        summary = summarize_components(rule_merged)
        summary["n_elementary"] = len(_raw)
        summary["n_favorable_elementary"] = sum(piece["favorable"] for piece in _raw)
        summary["risk_at_one"] = {
            "unreal": frac(risk_at(pieces, 1)),
            "bootstrap": frac(boot_value),
            "passive": frac(passive_value),
        }
        summary["advantage_at_one"] = risk_at(pieces, 1) < boot_value and risk_at(pieces, 1) < passive_value
        rule_regions[rule] = summary
        print(rule, "earliest", summary["earliest"], "unit", summary["total_length_in_unit"], "at1", summary["advantage_at_one"], flush=True)

    # Separate one-baseline components for the index rule.
    _raw_b, merged_b = components_versus(primary["sweeps"]["unreal_index"], boot)
    _raw_p, merged_p = components_versus(primary["sweeps"]["unreal_index"], passive)

    # Count-state decomposition at epsilon 1.
    decompositions = {
        "bootstrap": decomposition(primary["records"], "unreal_index", "bootstrap_index", primary["denominator"]),
        "passive": decomposition(primary["records"], "unreal_index", "passive", primary["denominator"]),
    }
    mass_both = 0
    mass_either_tie = 0
    for record in primary["records"]:
        beat_b = record["packed"]["unreal_index"] < record["packed"]["bootstrap_index"]
        beat_p = record["packed"]["unreal_index"] < record["packed"]["passive"]
        tie_b = record["packed"]["unreal_index"] == record["packed"]["bootstrap_index"]
        tie_p = record["packed"]["unreal_index"] == record["packed"]["passive"]
        if beat_b and beat_p:
            mass_both += record["mass"]
        if tie_b or tie_p:
            mass_either_tie += record["mass"]
    check_b = decompositions["bootstrap"]["positive_contribution"] + decompositions["bootstrap"]["negative_contribution"]
    if check_b != headline["bootstrap"] - headline["unreal"]:
        raise RuntimeError("bootstrap decomposition does not add up")
    check_p = decompositions["passive"]["positive_contribution"] + decompositions["passive"]["negative_contribution"]
    if check_p != headline["passive"] - headline["unreal"]:
        raise RuntimeError("passive decomposition does not add up")

    influential = {}
    for label, parts in decompositions.items():
        seen = set()
        ordered_counts = []
        for bucket in (list(reversed(parts["high"])), parts["low"]):
            taken = 0
            for _weighted, _gap, record in bucket:
                if record["counts"] in seen:
                    continue
                seen.add(record["counts"])
                ordered_counts.append(record["counts"])
                taken += 1
                if taken == 4:
                    break
        influential[label] = ordered_counts

    snapshots = {}
    for label, counts_list in influential.items():
        snapshots[label] = []
        for counts in counts_list:
            snap = state_snapshot(catalog, counts, LAMBDAS["0.05"], 1, RANKS["index"])
            entry_by_lambda = {}
            queries_by_lambda = {}
            for lam_label, lam in LAMBDAS.items():
                other = state_snapshot(catalog, counts, lam, 1, RANKS["index"])
                entry_by_lambda[lam_label] = [
                    {"text": row["text"], "entry": None if row["entry"] is None else frac(row["entry"]), "optimal": row["optimal"]}
                    for row in other["trees"]
                    if row["entry"] is not None and row["entry"] <= 2
                ]
                queries_by_lambda[lam_label] = {
                    "unreal": other["unreal_query"],
                    "bootstrap": other["bootstrap_query"],
                    "signatures": other["n_signatures"],
                    "members": other["n_members"],
                }
            public = public_snapshot(snap)
            public["queries_by_lambda"] = queries_by_lambda
            public["entries_through_two"] = entry_by_lambda
            record = next(row for row in primary["records"] if row["counts"] == counts)
            public["probability"] = frac(Fraction(record["mass"], population))
            # Packed integers share denominator = 8^n * risk_den * tie_den.
            scale = Fraction(population, primary["denominator"])
            public["risk"] = {
                key: frac(record["packed"][key] * scale)
                for key in ("unreal_index", "bootstrap_index", "passive", "unreal_uniform", "bootstrap_uniform")
            }
            public["contribution_bootstrap"] = frac(record["mass"] * (record["packed"]["bootstrap_index"] - record["packed"]["unreal_index"]) * scale / population)
            public["contribution_passive"] = frac(record["mass"] * (record["packed"]["passive"] - record["packed"]["unreal_index"]) * scale / population)
            snapshots[label].append(public)
            print("state", counts, "Uq", snap["unreal_query"], "Bq", snap["bootstrap_query"], flush=True)

    # Lambda grid, index rule, epsilon 1 and the favorable summary.
    lambda_rows = {}
    for label, result in results.items():
        pieces = result["sweeps"]["unreal_index"]
        boot_value = result["constants"]["bootstrap_index"]
        passive_value = result["constants"]["passive"]
        _raw, rule_merged = simultaneous(pieces, boot_value, passive_value)
        summary = summarize_components(rule_merged)
        lambda_rows[label] = {
            "unreal_at_0": frac(risk_at(pieces, 0)),
            "unreal_at_1": frac(risk_at(pieces, 1)),
            "bootstrap": frac(boot_value),
            "passive": frac(passive_value),
            "advantage_at_one": risk_at(pieces, 1) < boot_value and risk_at(pieces, 1) < passive_value,
            "earliest": summary["earliest"],
            "total_length_in_unit": summary["total_length_in_unit"],
            "n_components": summary["n_components"],
            "n_intersecting_unit": summary["n_intersecting_unit"],
            "terminal_unbounded": summary["terminal_unbounded"],
            "unit_components": summary["unit_components"],
        }
        print("lam", label, lambda_rows[label]["unreal_at_1"], lambda_rows[label]["advantage_at_one"], lambda_rows[label]["earliest"], flush=True)

    erm_boot = uniform_erm["constants"]["bootstrap_index"]
    erm_passive = uniform_erm["constants"]["passive"]
    erm_unreal = risk_at(uniform_erm["sweeps"]["unreal_index"], 1)
    _raw, erm_merged = simultaneous(uniform_erm["sweeps"]["unreal_index"], erm_boot, erm_passive)
    erm_summary = summarize_components(erm_merged)
    erm_block = {
        "unreal_at_1": frac(erm_unreal),
        "bootstrap": frac(erm_boot),
        "passive": frac(erm_passive),
        "advantage_at_one": erm_unreal < erm_boot and erm_unreal < erm_passive,
        "earliest": erm_summary["earliest"],
        "total_length_in_unit": erm_summary["total_length_in_unit"],
        "n_intersecting_unit": erm_summary["n_intersecting_unit"],
        "initial_optima_tie_probability": frac(primary["initial_optima_tie_mass"]),
        "bootstrap_draw_tie_probability": frac(primary["bootstrap_draw_tie_probability"]),
    }
    print("uniform ERM", erm_block["unreal_at_1"], erm_block["advantage_at_one"], flush=True)

    # Structural events.
    true_cache = {}

    def is_true(record):
        counts = record["counts"]
        if counts not in true_cache:
            trees, sst = catalog.by_counts[counts]
            winner, _tied, _objective = select_tree(trees, sst, LAMBDAS["0.05"])
            true_cache[counts] = winner.text == TRUE_TREE
        return true_cache[counts]

    events = {
        "all_four_regimes": lambda record: all(status > 0 for status in regime_status(record["counts"])),
        "unresolved_duplicate": lambda record: all(status > 0 for status in regime_status(record["counts"]))
        and any(status == 1 for status in regime_status(record["counts"])),
        "missing_regime": lambda record: any(status == 0 for status in regime_status(record["counts"])),
        "predictive_disagreement": lambda record: committee_at(record)[1] >= 2,
        "true_tree_optimal": is_true,
    }
    event_rows = {}
    packed_scale = Fraction(population, primary["denominator"])
    for name, predicate in events.items():
        stats = event_report(
            primary["records"], predicate, population, "bootstrap_index", "passive", "unreal_index"
        )
        if not stats["defined"]:
            event_rows[name] = stats
            continue
        event_rows[name] = {
            "probability": frac(stats["probability"]),
            "mean_advantage_bootstrap": frac(stats["conditional_packed_advantage_bootstrap"] * packed_scale),
            "mean_advantage_passive": frac(stats["conditional_packed_advantage_passive"] * packed_scale),
            "mean_outside_disadvantage_bootstrap": frac(stats["outside_packed_disadvantage_bootstrap"] * packed_scale),
            "mean_outside_disadvantage_passive": frac(stats["outside_packed_disadvantage_passive"] * packed_scale),
            "min_advantage_bootstrap": frac(stats["min_packed_bootstrap"] * packed_scale),
            "min_advantage_passive": frac(stats["min_packed_passive"] * packed_scale),
            "max_outside_disadvantage_bootstrap": frac(stats["max_packed_disadvantage_bootstrap"] * packed_scale),
            "max_outside_disadvantage_passive": frac(stats["max_packed_disadvantage_passive"] * packed_scale),
            "mean_certificate_bootstrap": stats["mean_certificate_bootstrap"],
            "mean_certificate_passive": stats["mean_certificate_passive"],
            "worst_certificate_bootstrap": stats["worst_certificate_bootstrap"],
            "worst_certificate_passive": stats["worst_certificate_passive"],
        }
        print(name, event_rows[name]["probability"], "certB", stats["mean_certificate_bootstrap"], "certP", stats["mean_certificate_passive"], flush=True)

    # Population perturbations and a certified single-transfer radius.
    print("polynomials", flush=True)
    boot_table = monomial_table(primary["records"], "bootstrap_index", "unreal_index")
    pass_table = monomial_table(primary["records"], "passive", "unreal_index")
    uniform_gap_b = sum(boot_table.values()) / (N_ATOMS**9)
    uniform_gap_p = sum(pass_table.values()) / (N_ATOMS**9)
    if uniform_gap_b != headline["bootstrap"] - headline["unreal"]:
        raise RuntimeError("monomial table does not match the bootstrap gap")
    transfers = []
    certified = []
    for source in range(N_ATOMS):
        for dest in range(N_ATOMS):
            if source == dest:
                continue
            poly_b = transfer_difference(primary["records"], source, dest, "bootstrap_index", "unreal_index")
            poly_p = transfer_difference(primary["records"], source, dest, "passive", "unreal_index")
            if source == 0 and dest == 1:
                if poly_value(poly_b, 0) != headline["bootstrap"] - headline["unreal"]:
                    raise RuntimeError("transfer polynomial does not recover the uniform bootstrap gap")
                if poly_value(poly_p, 0) != headline["passive"] - headline["unreal"]:
                    raise RuntimeError("transfer polynomial does not recover the uniform passive gap")
            proved = min(lipschitz_radius(poly_b), lipschitz_radius(poly_p))
            evaluated = min(grid_positive_radius(poly_b), grid_positive_radius(poly_p))
            certified.append(
                {
                    "source": source,
                    "dest": dest,
                    "certified_radius": frac(proved),
                    "evaluated_radius": frac(evaluated),
                }
            )
            for delta in (Fraction(1, 100), Fraction(1, 50), Fraction(1, 20)):
                point = list(uniform)
                point[source] -= delta
                point[dest] += delta
                point = tuple(point)
                value_u = algebraic_risk(primary["records"], lambda row: row["sqerr"]["unreal_index"], point, point)
                value_b = algebraic_risk(primary["records"], lambda row: row["sqerr"]["bootstrap_index"], point, point)
                value_p = algebraic_risk(primary["records"], lambda row: row["sqerr"]["passive"], point, point)
                transfers.append(
                    {
                        "source": source,
                        "dest": dest,
                        "delta": frac(delta),
                        "unreal": frac(value_u),
                        "bootstrap": frac(value_b),
                        "passive": frac(value_p),
                        "beats_both": value_u < value_b and value_u < value_p,
                    }
                )
    min_radius = min(Fraction(row["certified_radius"]) for row in certified)
    min_evaluated = min(Fraction(row["evaluated_radius"]) for row in certified)
    print("min certified transfer", frac(min_radius), "min evaluated", frac(min_evaluated), flush=True)
    box_rows = []
    for radius in (Fraction(1, 1024), Fraction(1, 512), Fraction(1, 256), Fraction(1, 128), Fraction(1, 64)):
        low = Fraction(1, 8) - radius
        high = Fraction(1, 8) + radius
        lower_b = box_lower(boot_table, low, high)
        lower_p = box_lower(pass_table, low, high)
        box_rows.append(
            {
                "radius": frac(radius),
                "lower_bootstrap_gap": frac(lower_b),
                "lower_passive_gap": frac(lower_p),
                "certified": lower_b > 0 and lower_p > 0,
            }
        )
        print("box", float(radius), lower_b > 0 and lower_p > 0, flush=True)

    # A few Q ≠ P checks: move sampling only, or evaluation only.
    separated = []
    for source, dest, delta in ((0, 7, Fraction(1, 50)), (4, 5, Fraction(1, 50)), (0, 4, Fraction(1, 20))):
        moved = list(uniform)
        moved[source] -= delta
        moved[dest] += delta
        moved = tuple(moved)
        for label, p, q in (
            ("Q moved, P uniform", uniform, moved),
            ("P moved, Q uniform", moved, uniform),
            ("both moved", moved, moved),
        ):
            value_u = algebraic_risk(primary["records"], lambda row: row["sqerr"]["unreal_index"], p, q)
            value_b = algebraic_risk(primary["records"], lambda row: row["sqerr"]["bootstrap_index"], p, q)
            value_p = algebraic_risk(primary["records"], lambda row: row["sqerr"]["passive"], p, q)
            separated.append(
                {
                    "label": label,
                    "source": source,
                    "dest": dest,
                    "delta": frac(delta),
                    "beats_both": value_u < value_b and value_u < value_p,
                    "gap_bootstrap": frac(value_b - value_u),
                    "gap_passive": frac(value_p - value_u),
                }
            )

    n_transfer_fail = sum(not row["beats_both"] for row in transfers)
    plot_steps(primary["sweeps"]["unreal_index"], boot, passive, OUTPUT / "design_b_epsilon.png")

    payload = {
        "n": 8,
        "lambda_primary": "1/20",
        "headline": {name: frac(value) for name, value in headline.items()},
        "headline_float": {name: float(value) for name, value in headline.items()},
        "tolerances": {
            "min_objective_gap": frac(primary["min_objective_gap"]),
            "min_variance_gap": frac(primary["min_variance_gap"]),
            "min_positive_slack_at_epsilon_one": frac(primary["min_positive_slack_at_epsilon_one"]),
        },
        "index_region": index_summary,
        "versus_bootstrap": summarize_components(merged_b),
        "versus_passive": summarize_components(merged_p),
        "rules": rule_regions,
        "elementary_index": [public_piece(piece, boot, passive) for piece in raw],
        "decomposition": {
            "probability_beats_both": frac(Fraction(mass_both, population)),
            "bootstrap": {
                "positive": frac(decompositions["bootstrap"]["positive_contribution"]),
                "negative": frac(decompositions["bootstrap"]["negative_contribution"]),
                "mass_favor": frac(Fraction(decompositions["bootstrap"]["mass_favor"], population)),
                "mass_against": frac(Fraction(decompositions["bootstrap"]["mass_against"], population)),
                "mass_tie": frac(Fraction(decompositions["bootstrap"]["mass_tie"], population)),
            },
            "passive": {
                "positive": frac(decompositions["passive"]["positive_contribution"]),
                "negative": frac(decompositions["passive"]["negative_contribution"]),
                "mass_favor": frac(Fraction(decompositions["passive"]["mass_favor"], population)),
                "mass_against": frac(Fraction(decompositions["passive"]["mass_against"], population)),
                "mass_tie": frac(Fraction(decompositions["passive"]["mass_tie"], population)),
            },
        },
        "snapshots": snapshots,
        "lambdas": lambda_rows,
        "uniform_erm": erm_block,
        "events": event_rows,
        "polynomial": {
            "degree": 9,
            "uniform_gap_bootstrap": frac(uniform_gap_b),
            "uniform_gap_passive": frac(uniform_gap_p),
            "min_certified_transfer": frac(min_radius),
            "min_evaluated_transfer": frac(min_evaluated),
            "certified_transfers": certified,
            "prespecified_transfers": transfers,
            "n_prespecified_failures": n_transfer_fail,
            "box": box_rows,
            "separated_pq": separated,
        },
        "seconds": time.perf_counter() - started,
    }
    (OUTPUT / "stage4_summary.json").write_text(json.dumps(payload))
    print(f"wrote {OUTPUT / 'stage4_summary.json'} in {payload['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
