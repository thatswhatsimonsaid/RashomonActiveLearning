"""Exact Stage 3 designs. This process does not call PySORTD.

n = 4 is checked before n = 6 and n = 8. A failed identity or variance
decomposition stops the run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.study3_regression.stage3.analysis import DesignCache, average_design
from experiments.study3_regression.stage3.designs import EPSILONS, FOUR_POPULATIONS, make_design

OUTPUT = Path(__file__).resolve().parent / "output"
FOUR_NS = (4, 6, 8)
LAMBDAS = (0.05, 0.01)


def _attach(name, evaluation):
    design = make_design(name)
    design["evaluation"] = tuple(evaluation)
    return design


def _check(result, label):
    for row in result["grid"]:
        probability = sum(bucket["probability"] for bucket in row["categories"].values())
        if abs(probability - 1.0) > 1e-8:
            raise RuntimeError(f"{label} category probabilities sum to {probability}")
        if row["max_decomposition_gap"] > 1e-6:
            raise RuntimeError(f"{label} variance decomposition gap {row['max_decomposition_gap']}")
        for baseline, identity in row["identity"].items():
            if abs(identity["identity_gap"]) > 1e-7:
                raise RuntimeError(f"{label} eps={row['epsilon']} {baseline} identity {identity['identity_gap']}")


def _compact_row(row):
    return {
        "epsilon": row["epsilon"],
        "query_probability": row["query_probability"],
        "no_query_probability": row["no_query_probability"],
        "no_query_initial_risk": row["no_query_initial_risk"],
        "unconditional": row["unconditional"],
        "conditional": row["conditional"],
        "identity": row["identity"],
        "categories": row["categories"],
        "zero_sst": row["zero_sst"],
        "positive_sst_no_disagreement": row["positive_sst_no_disagreement"],
        "unique_maximizer": row["unique_maximizer"],
        "omission_probability": row["omission_probability"],
        "between_share": row["between_share"],
        "within_share": row["within_share"],
        "max_decomposition_gap": row["max_decomposition_gap"],
    }


def _run_cell(name, n, lam, evaluation, sampling, keep_examples):
    started = time.perf_counter()
    cache = DesignCache(_attach(name, evaluation), n, 2)
    result = average_design(cache, lam, EPSILONS, sampling)
    _check(result, f"{name} n={n} lam={lam}")
    elapsed = time.perf_counter() - started
    payload = {
        "design": name,
        "n": n,
        "lambda": lam,
        "seconds": elapsed,
        "grid": [_compact_row(row) for row in result["grid"]],
        "sweep": result["sweep"],
    }
    if keep_examples:
        payload["examples"] = result["examples"]
    zero = result["grid"][0]
    print(
        f"{name} n={n} lam={lam} {elapsed:.2f}s "
        f"U {zero['unconditional']['unreal_index']:.4f} "
        f"B {zero['unconditional']['bootstrap_index']:.4f} "
        f"P {zero['unconditional']['passive']:.4f} "
        f"events {result['sweep']['n_risk_events']}",
        flush=True,
    )
    return payload


def _four():
    cells = []
    for n in FOUR_NS:
        for population, sampling in FOUR_POPULATIONS.items():
            keep = population in {"uniform", "mass_on_11"} and n in {4, 8}
            cells.append(_run_cell("four", n, 0.05, sampling, sampling, keep))
        cells.append(_run_cell("four", n, 0.01, FOUR_POPULATIONS["uniform"], FOUR_POPULATIONS["uniform"], False))
    return cells


def _three(sample_sizes):
    cells = []
    design = make_design("design_a")
    uniform = design["uniform"]
    for name in ("design_a", "design_b"):
        for lam in LAMBDAS:
            for n in sample_sizes:
                cells.append(_run_cell(name, n, lam, uniform, uniform, n == 4 and lam == 0.05))
    return cells


def _plot(four_cells, three_cells):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=False)
    for axis, kind, title in (
        (axes[0], "conditional", "Conditional on a legal query"),
        (axes[1], "unconditional", "Unconditional, no-query keeps the initial fit"),
    ):
        values = {method: [] for method in ("unreal_index", "bootstrap_index", "passive")}
        ns = []
        for n in FOUR_NS:
            row = _uniform_row(four_cells, n, 0.05, 0.0)
            ns.append(n)
            for method in values:
                values[method].append(row[kind][method])
        for method, label in (
            ("unreal_index", "UNREAL"),
            ("bootstrap_index", "Bootstrap ERM"),
            ("passive", "Passive"),
        ):
            axis.plot(ns, values[method], marker="o", label=label)
        axis.set_xticks(list(FOUR_NS))
        axis.set_xlabel("initial sample size")
        axis.set_title(title)
    axes[0].set_ylabel("population squared error")
    axes[1].legend(fontsize=8)
    figure.suptitle("Four-atom uniform design, depth 2, lambda 0.05, epsilon 0")
    figure.tight_layout()
    figure.savefig(OUTPUT / "four_atom_risk.png", dpi=140)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=False)
    for axis, name, title in (
        (axes[0], "design_a", "Design A, irrelevant X3"),
        (axes[1], "design_b", "Design B, three relevant features"),
    ):
        for n in FOUR_NS:
            rows = _design_rows(three_cells, name, n, 0.05)
            axis.plot(
                [row["epsilon"] for row in rows],
                [row["unconditional"]["unreal_index"] for row in rows],
                marker="o",
                label=f"UNREAL n={n}",
            )
        row = _design_rows(three_cells, name, 4, 0.05)[0]
        axis.axhline(row["unconditional"]["passive"], color="0.4", linestyle=":", label="Passive n=4")
        axis.axhline(row["unconditional"]["bootstrap_index"], color="0.2", linestyle="--", label="Bootstrap n=4")
        axis.set_xlabel("epsilon")
        axis.set_title(title)
    axes[0].set_ylabel("unconditional squared error")
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT / "three_feature_risk.png", dpi=140)
    plt.close(figure)


def _is_uniform(cell):
    return True


def _uniform_row(cells, n, lam, epsilon):
    matches = [
        row
        for cell in cells
        if cell["n"] == n and cell["lambda"] == lam and cell["design"] == "four"
        for row in cell["grid"]
        if row["epsilon"] == epsilon and _cell_population(cell) == "uniform"
    ]
    return matches[0]


def _cell_population(cell):
    return cell.get("population", "uniform")


def _design_rows(cells, name, n, lam):
    for cell in cells:
        if cell["design"] == name and cell["n"] == n and cell["lambda"] == lam:
            return cell["grid"]
    raise KeyError((name, n, lam))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    four = []
    for n in FOUR_NS:
        for population, sampling in FOUR_POPULATIONS.items():
            cell = _run_cell("four", n, 0.05, sampling, sampling, population in {"uniform", "mass_on_11"} and n in {4, 8})
            cell["population"] = population
            four.append(cell)
        cell = _run_cell("four", n, 0.01, FOUR_POPULATIONS["uniform"], FOUR_POPULATIONS["uniform"], False)
        cell["population"] = "uniform"
        four.append(cell)
    # Verify the three-feature implementation at n = 4 before the larger samples.
    three = _three((4,))
    three.extend(_three((6, 8)))
    _plot(four, three)
    payload = {"four": four, "three": three}
    (OUTPUT / "stage3_summary.json").write_text(json.dumps(payload))
    print(f"wrote {OUTPUT / 'stage3_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
