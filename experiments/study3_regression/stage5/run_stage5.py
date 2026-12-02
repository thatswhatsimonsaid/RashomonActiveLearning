"""Stage 5 runner: bootstrap laws, the epsilon-alpha map, and the noise pilot.

The exact half uses Design B, n = 8, and the four prespecified penalties. The
noise half is the prespecified Designs A/B pilot. Nothing here searches for a
new data-generating process.
"""

from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.set_int_max_str_digits(0)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from experiments.study3_regression.stage4.exact import Catalog
from experiments.study3_regression.stage5.laws import (
    alpha_risk_steps,
    audit,
    explain_weights,
    population_at,
    risk_at_epsilon,
    state_transitions,
    stratum_gaps,
)
from experiments.study3_regression.stage5.noise import run_pilot

OUTPUT = Path(__file__).resolve().parent / "output"
LAMBDAS = (Fraction(1, 100), Fraction(1, 25), Fraction(1, 20), Fraction(3, 50))
EXAMPLES = (
    (3, 0, 2, 0, 0, 2, 1, 0),
    (3, 0, 3, 0, 0, 0, 1, 1),
    (2, 0, 1, 2, 0, 2, 1, 0),
    (1, 0, 3, 0, 0, 0, 1, 3),
    (2, 0, 1, 0, 0, 0, 2, 3),
    (2, 1, 2, 1, 0, 2, 0, 0),
)
# Stage 4 index tie-break, Design B, n=8, lambda=1/20. The last component is unbounded.
STAGE4_UNIT = (
    (Fraction(131, 201), Fraction(240, 367)),
    (Fraction(409, 624), Fraction(4541, 6903)),
    (Fraction(227, 321), Fraction(737, 1029)),
    (Fraction(8, 11), Fraction(239, 324)),
    (Fraction(583, 789), None),
)
HEADLINE = {
    "deterministic": Fraction(401987131, 754974720),
    "uniform": Fraction(73613267, 150994944),
    "passive": Fraction(84724752871, 158544691200),
    "unreal_at_1": Fraction(171309889, 330301440),
    "unreal_at_0": Fraction(1159871957, 1761607680),
    "tie_probability": Fraction(10765429171, 17138581504),
}


def _text(value):
    if isinstance(value, Fraction):
        bits = value.numerator.bit_length() + value.denominator.bit_length()
        rendered = f"{value.numerator}/{value.denominator}"
        if bits > 20000:
            return {"float": float(value), "bits": bits}
        return rendered
    if isinstance(value, dict):
        return {str(key): _text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_text(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _length(pieces):
    total = Fraction(0)
    for piece in pieces:
        hi = piece["hi"] if piece["hi"] is not None else Fraction(1)
        total += max(Fraction(0), min(hi, 1) - max(piece["lo"], 0))
    return total


def _add(bucket, lo, hi):
    if hi <= lo:
        return
    if bucket and bucket[-1]["hi"] == lo:
        bucket[-1]["hi"] = hi
    else:
        bucket.append({"lo": lo, "hi": hi})


def _alpha_sets(steps, threshold, passive):
    """Positive-length subsets of [0, 1]. Shells that contain the threshold are unresolved."""
    joint = []
    bootstrap = []
    unresolved = []
    for piece in steps:
        lo = max(piece["lo"], Fraction(0))
        hi = min(piece["hi"], Fraction(1))
        if hi <= lo:
            continue
        beats_passive = threshold < passive
        if piece["shell"]:
            if threshold < piece["low"]:
                _add(joint if beats_passive else bootstrap, lo, hi)
            elif threshold < piece["high"] and beats_passive:
                _add(unresolved, lo, hi)
            elif threshold < piece["high"]:
                _add(unresolved, lo, hi)
            continue
        if threshold < piece["risk"]:
            _add(joint if beats_passive else bootstrap, lo, hi)
    return joint, bootstrap, unresolved


def _prefix(pieces):
    """Largest a such that [0, a] is covered by ``pieces``, or 0 if 0 is missed."""
    if not pieces or pieces[0]["lo"] > 0:
        return Fraction(0)
    cursor = pieces[0]["hi"]
    for piece in pieces[1:]:
        if piece["lo"] != cursor:
            break
        cursor = piece["hi"]
    return min(cursor, Fraction(1))


def _supremum(pieces):
    if not pieces:
        return Fraction(0)
    return min(max(piece["hi"] for piece in pieces), Fraction(1))


def _epsilon_components(pieces, boot, passive):
    found = []
    for piece in pieces:
        if not (piece["risk"] < boot and piece["risk"] < passive):
            continue
        hi = piece["hi"]
        if found and found[-1]["hi"] == piece["lo"]:
            found[-1]["hi"] = hi
        else:
            found.append({"lo": piece["lo"], "hi": hi})
    return found


def _example(catalog, lam, record):
    weights = explain_weights(catalog, lam, record["counts"])
    rank = tuple(range(8))
    transitions = state_transitions(record, rank)
    eligible = list(record["eligible"])
    det_order = sorted(eligible, key=lambda atom: (-weights["variance"][atom]["deterministic"], atom))
    uni_order = sorted(eligible, key=lambda atom: (-weights["variance"][atom]["uniform"], atom))
    return {
        "counts": record["counts"],
        "mass": record["mass"],
        "queries": {"det": record["det_query"], "uniform": record["uni_query"], "average": record["avg_query"]},
        "risks": {atom: record["risks"][atom] for atom in eligible},
        "tie_draw_probability": weights["tie_draw_probability"],
        "deterministic_weights": weights["deterministic"],
        "uniform_weights": weights["uniform"],
        "structures_missed_by_deterministic": weights["structures_only_in_uniform"],
        "variance_order_det": det_order,
        "variance_order_uniform": uni_order,
        "variance": {str(atom): weights["variance"][atom] for atom in eligible},
        "transitions": [
            {"lo": piece["lo"], "hi": piece["hi"], "query": piece["query"]} for piece in transitions
        ],
    }


def _cell(catalog, lam, check_grid):
    started = time.perf_counter()
    out = audit(catalog, lam)
    steps = alpha_risk_steps(out["records"], out["risk_scale"])
    if check_grid:
        if population_at(out["records"], 0, out["risk_scale"]) != out["risks"]["deterministic"]:
            raise RuntimeError("alpha 0 does not reproduce law 1")
        if population_at(out["records"], 1, out["risk_scale"]) != out["risks"]["uniform"]:
            raise RuntimeError("alpha 1 does not reproduce law 2")
        # An exact root can make the tie-break differ from the interior limit.
        # The step function is the interior value, so checks use piece midpoints.
        exact = [piece for piece in steps if not piece["shell"]]
        shells = [piece for piece in steps if piece["shell"]]
        for piece in exact[:: max(1, len(exact) // 8)]:
            mid = (piece["lo"] + min(piece["hi"], Fraction(1))) / 2
            if not piece["lo"] < mid < piece["hi"]:
                continue
            if population_at(out["records"], mid, out["risk_scale"]) != piece["risk"]:
                raise RuntimeError(f"step function missed {mid}")
        for piece in shells[:: max(1, len(shells) // 4)]:
            mid = (piece["lo"] + piece["hi"]) / 2
            direct = population_at(out["records"], mid, out["risk_scale"])
            if not piece["low"] <= direct <= piece["high"]:
                raise RuntimeError(f"shell bound missed {mid}")
    risks = out["risks"]
    passive = risks["passive"]
    profiles = {}
    for name, epsilon in (("at_0", Fraction(0)), ("at_1", Fraction(1))):
        threshold = risk_at_epsilon(out["unreal_pieces"], epsilon)
        joint, bootstrap, unresolved = _alpha_sets(steps, threshold, passive)
        profiles[name] = {
            "threshold": threshold,
            "joint": joint,
            "bootstrap_only": bootstrap,
            "unresolved": unresolved,
            "joint_length": _length(joint),
            "bootstrap_length": _length(joint) + _length(bootstrap),
            "unresolved_length": _length(unresolved),
            "certified_prefix": _prefix(joint),
            "joint_supremum": _supremum(joint),
            "beats_deterministic": threshold < risks["deterministic"] and threshold < passive,
            "beats_uniform": threshold < risks["uniform"] and threshold < passive,
            "beats_average": threshold < risks["average"] and threshold < passive,
            "beats_passive": threshold < passive,
        }
    # Area of the unit square. Epsilon pieces are exact. Alpha shells stay unresolved.
    area_joint = [Fraction(0), Fraction(0)]
    area_bootstrap = [Fraction(0), Fraction(0)]
    area_passive = Fraction(0)
    for piece in out["unreal_pieces"]:
        lo = max(piece["lo"], Fraction(0))
        hi = Fraction(1) if piece["hi"] is None else min(piece["hi"], Fraction(1))
        width = hi - lo
        if width <= 0:
            continue
        joint, bootstrap, unresolved = _alpha_sets(steps, piece["risk"], passive)
        joint_len = _length(joint)
        boot_len = joint_len + _length(bootstrap)
        unres = _length(unresolved)
        area_joint[0] += width * joint_len
        area_joint[1] += width * (joint_len + unres)
        area_bootstrap[0] += width * boot_len
        area_bootstrap[1] += width * (boot_len + unres)
        if piece["risk"] < passive:
            area_passive += width
    strata = stratum_gaps(out["records"], out["population"], out["risk_scale"])
    gap_det = sum(row["gap_det"] for row in strata)
    if gap_det != risks["deterministic"] - risks["unreal_at_1"]:
        raise RuntimeError("stratum gaps do not add to the population gap")
    shell_measure = sum((piece["hi"] - piece["lo"]) for piece in steps if piece["shell"] and piece["hi"] > piece["lo"])
    print(
        f"lambda {lam} risks det {float(risks['deterministic']):.6f} "
        f"uni {float(risks['uniform']):.6f} avg {float(risks['average']):.6f} "
        f"U1 {float(risks['unreal_at_1']):.6f} in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return {
        "lambda": lam,
        "risks": risks,
        "tie_probability_eligible_states": out["tie_probability"],
        "tie_probability_all_datasets": out["tie_probability_all_datasets"],
        "within_share_of_uniform_variance": out["within_share"],
        "epsilon_components_vs_law1": _epsilon_components(
            out["unreal_pieces"], risks["deterministic"], passive
        ),
        "profiles": profiles,
        "area": {
            "joint_low": area_joint[0],
            "joint_high": area_joint[1],
            "bootstrap_low": area_bootstrap[0],
            "bootstrap_high": area_bootstrap[1],
            "passive": area_passive,
        },
        "shell_measure": shell_measure,
        "strata": strata,
        "alpha_steps": [
            {
                "lo": piece["lo"],
                "hi": piece["hi"],
                "risk": piece["risk"],
                "low": piece.get("low"),
                "high": piece.get("high"),
                "shell": piece["shell"],
            }
            for piece in steps
        ],
        "unreal_pieces": out["unreal_pieces"],
        "records": out["records"],
        "risk_scale": out["risk_scale"],
    }


def _plot(primary):
    steps = primary["alpha_steps"]
    pieces = primary["unreal_pieces"]
    passive = primary["risks"]["passive"]
    grid = 240
    image = np.zeros((grid, grid))
    epsilons = [Fraction(index, grid) for index in range(grid)]
    alphas = [Fraction(index, grid) + Fraction(1, 2 * grid) for index in range(grid)]
    unreal = [risk_at_epsilon(pieces, epsilon) for epsilon in epsilons]
    boot = []
    for alpha in alphas:
        piece = next(item for item in steps if item["lo"] <= alpha < item["hi"] or (alpha == 1 and item["hi"] == 1))
        if piece["shell"]:
            boot.append(None)
        else:
            boot.append(piece["risk"])
    for row, threshold in enumerate(unreal):
        beats_passive = threshold < passive
        for col, risk in enumerate(boot):
            if risk is None:
                image[row, col] = 4
            elif threshold < risk and beats_passive:
                image[row, col] = 3
            elif threshold < risk:
                image[row, col] = 1
            elif beats_passive:
                image[row, col] = 2
    figure, axis = plt.subplots(figsize=(7.4, 5.4))
    colors = ["#2b2d42", "#f4a261", "#2a9d8f", "#588157", "#d8d8d8"]
    axis.imshow(
        image,
        origin="lower",
        aspect="auto",
        extent=(0, 1, 0, 1),
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=4.5,
        interpolation="nearest",
    )
    axis.set_xlabel("bootstrap tie weight α")
    axis.set_ylabel("Rashomon ε")
    axis.set_title("Design B, n = 8, λ = 1/20")
    axis.legend(
        handles=[
            Patch(facecolor=colors[3], edgecolor="none", label="beats Qα and passive"),
            Patch(facecolor=colors[2], edgecolor="none", label="beats passive only"),
            Patch(facecolor=colors[1], edgecolor="none", label="beats Qα only"),
            Patch(facecolor=colors[0], edgecolor="none", label="beats neither"),
            Patch(facecolor=colors[4], edgecolor="none", label="unresolved shell"),
        ],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
    )
    figure.tight_layout()
    path = OUTPUT / "epsilon_alpha.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return str(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    catalog = Catalog(8)
    print(f"catalog {time.perf_counter() - started:.1f}s", flush=True)
    cells = []
    for lam in LAMBDAS:
        cells.append(_cell(catalog, lam, check_grid=(lam == Fraction(1, 20))))
    primary = next(cell for cell in cells if cell["lambda"] == Fraction(1, 20))
    for name, expected in HEADLINE.items():
        got = primary["tie_probability_eligible_states"] if name == "tie_probability" else primary["risks"][name]
        if got != expected:
            raise RuntimeError(f"{name} is {got}, expected {expected}")
    components = primary["epsilon_components_vs_law1"]
    if len(components) != len(STAGE4_UNIT):
        raise RuntimeError(f"epsilon components {components} do not match Stage 4")
    for got, expected in zip(components, STAGE4_UNIT):
        if got["lo"] != expected[0] or got["hi"] != expected[1]:
            raise RuntimeError(f"component {got} != {expected}")
    examples = []
    by_counts = {record["counts"]: record for record in primary["records"]}
    for lam in LAMBDAS:
        cell = next(item for item in cells if item["lambda"] == lam)
        lookup = {record["counts"]: record for record in cell["records"]}
        for counts in EXAMPLES:
            examples.append({"lambda": lam, **_example(catalog, lam, lookup[counts])})
    del by_counts
    plot = _plot(primary)
    print("noise pilot", flush=True)
    pilot = run_pilot()
    payload = {
        "design": "design_b",
        "n": 8,
        "laws": {
            "1": "deterministic tie-broken optimal tree on each bootstrap draw",
            "2": "uniform over optimal tree structures on each bootstrap draw",
            "3": "variance of the averaged optimal prediction on each bootstrap draw",
            "identified_0.487521": "law 2",
            "stage4_fraction": "73613267/150994944",
        },
        "cells": [
            {key: value for key, value in cell.items() if key not in {"records", "risk_scale", "alpha_steps", "unreal_pieces"}}
            | {
                "alpha_curve": [
                    piece for piece in cell["alpha_steps"]
                ],
            }
            for cell in cells
        ],
        "examples": examples,
        "noise": pilot,
        "plot": plot,
        "seconds": time.perf_counter() - started,
    }
    # The alpha curve is exact but large. Keep it for lambda 1/20 only.
    for cell, stored in zip(cells, payload["cells"]):
        if cell["lambda"] != Fraction(1, 20):
            stored["alpha_curve"] = [
                piece for piece in cell["alpha_steps"] if piece["shell"] or piece["lo"] == 0 or piece["hi"] == 1
            ]
            stored["alpha_curve_note"] = "endpoints and shells only; interior risk is in the profiles"
        else:
            stored["alpha_curve_note"] = "full certified step function"
    path = OUTPUT / "stage5_summary.json"
    path.write_text(json.dumps(_text(payload)))
    print(f"wrote {path} in {payload['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
