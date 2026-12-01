"""Summarize the exact one-step designs and write the tables the report uses."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.study3_regression.stage2.experiment import EPSILONS, average_states, evaluate_state
from experiments.study3_regression.stage2.trees import critical_epsilons, enumerate_fitted

OUTPUT = Path(__file__).resolve().parent / "output"

POPULATIONS = {
    "uniform": (0.25, 0.25, 0.25, 0.25),
    "mass_on_00": (0.7, 0.1, 0.1, 0.1),
    "mass_on_11": (0.1, 0.1, 0.1, 0.7),
    "mass_on_x1_0": (0.4, 0.4, 0.1, 0.1),
    "mass_on_x1_1": (0.15, 0.15, 0.35, 0.35),
}

CONDITIONAL = {
    "one_each": (1, 1, 1, 1),
    "missing_informative": (3, 0, 1, 0),
    "only_x1_0": (2, 2, 0, 0),
    "missing_11": (2, 1, 1, 0),
    "single_atom": (4, 0, 0, 0),
}


def _compact(summary):
    return {
        key: summary[key]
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
            "query_probability",
            "no_query_probability",
            "query_states",
        )
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    designs = []
    lam = 0.05
    for name, probabilities in POPULATIONS.items():
        for depth in (1, 2):
            for n in (4, 6, 8):
                rows = []
                for epsilon in EPSILONS:
                    row = _compact(average_states(n, lam, depth, epsilon, probabilities, probabilities))
                    row["epsilon"] = epsilon
                    row["n"] = n
                    row["lambda"] = lam
                    row["max_depth"] = depth
                    row["population"] = name
                    row["sampling_equals_evaluation"] = True
                    rows.append(row)
                designs.extend(rows)
                print(f"done {name} depth {depth} n {n}", flush=True)

    # One design with Q different from P. Not chosen to favor any method.
    mismatched = [
        _compact(
            average_states(
                4,
                lam,
                2,
                epsilon,
                POPULATIONS["mass_on_00"],
                POPULATIONS["uniform"],
            )
        )
        for epsilon in EPSILONS
    ]
    for row, epsilon in zip(mismatched, EPSILONS):
        row["epsilon"] = epsilon
        row["n"] = 4
        row["lambda"] = lam
        row["max_depth"] = 2
        row["population"] = "evaluate_mass_on_00_sample_uniform"
        row["sampling_equals_evaluation"] = False
    designs.extend(mismatched)

    sensitivity = [
        _compact(average_states(4, 0.01, 2, epsilon, POPULATIONS["uniform"], POPULATIONS["uniform"]))
        for epsilon in EPSILONS
    ]
    for row, epsilon in zip(sensitivity, EPSILONS):
        row["epsilon"] = epsilon
        row["n"] = 4
        row["lambda"] = 0.01
        row["max_depth"] = 2
        row["population"] = "uniform"
        row["sampling_equals_evaluation"] = True
        row["note"] = "lambda_0.01"
    designs.extend(sensitivity)

    conditional = []
    uniform = POPULATIONS["uniform"]
    for label, counts in CONDITIONAL.items():
        trees = enumerate_fitted(counts, lam, 2)
        entry = {
            "label": label,
            "counts": list(counts),
            "critical_epsilons": critical_epsilons(trees),
            "by_epsilon": [],
        }
        for epsilon in EPSILONS:
            outcome = evaluate_state(counts, lam, 2, epsilon, uniform)
            if outcome is None:
                entry["by_epsilon"].append({"epsilon": epsilon, "eligible": []})
                continue
            entry["by_epsilon"].append(
                {
                    "epsilon": epsilon,
                    "eligible": outcome["eligible"],
                    "committee_size": outcome["committee_size"],
                    "unique_signatures": outcome["unique_signatures"],
                    "optimal_objective": outcome["optimal_objective"],
                    "pre_risk": outcome["pre_risk"],
                    "unreal_query": outcome["unreal_query"],
                    "bootstrap_query": outcome["bootstrap_query"],
                    "oracle_query": outcome["oracle_query"],
                    "unreal_risk": outcome["unreal_risk"],
                    "bootstrap_risk": outcome["bootstrap_risk"],
                    "passive_risk": outcome["passive_risk"],
                    "oracle_risk": outcome["oracle_risk"],
                    "query_risk": outcome["query_risk"],
                    "unreal_tie_count": outcome["unreal_tie_count"],
                    "tie_changes_risk": outcome["risks_differ_inside_unreal_tie"],
                }
            )
        conditional.append(entry)

    payload = {"lambda_primary": lam, "designs": designs, "conditional": conditional}
    (OUTPUT / "exact_summary.json").write_text(json.dumps(payload, indent=2))
    _plot(designs)
    print(f"wrote {OUTPUT / 'exact_summary.json'}")


def _plot(designs):
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for axis, n in zip(axes, (4, 6, 8)):
        rows = [
            row
            for row in designs
            if row["population"] == "uniform"
            and row["max_depth"] == 2
            and row["n"] == n
            and row["lambda"] == 0.05
            and row.get("note") != "lambda_0.01"
        ]
        rows.sort(key=lambda row: row["epsilon"])
        epsilons = [row["epsilon"] for row in rows]
        for key, label in (("unreal", "UNREAL"), ("bootstrap", "Bootstrap ERM"), ("passive", "Passive")):
            axis.plot(epsilons, [row[key] for row in rows], marker="o", label=label)
        axis.plot(epsilons, [row["oracle"] for row in rows], marker="x", linestyle=":", label="Oracle query")
        axis.set_title(f"n = {n}")
        axis.set_xlabel("epsilon")
        axis.set_xticks(epsilons)
        axis.tick_params(axis="x", labelrotation=45)
    axes[0].set_ylabel("one-step population risk")
    axes[2].legend(fontsize=8, loc="best")
    figure.suptitle("Uniform atoms, depth 2, lambda = 0.05")
    figure.tight_layout()
    figure.savefig(OUTPUT / "risk_vs_epsilon.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 3.6))
    for n in (4, 6, 8):
        rows = [
            row
            for row in designs
            if row["population"] == "uniform" and row["max_depth"] == 2 and row["n"] == n and row["lambda"] == 0.05
        ]
        rows.sort(key=lambda row: row["epsilon"])
        axis.plot(
            [row["epsilon"] for row in rows],
            [row["unreal_matches_oracle"] for row in rows],
            marker="o",
            label=f"UNREAL n={n}",
        )
        axis.plot(
            [row["epsilon"] for row in rows],
            [row["bootstrap_matches_oracle"] for row in rows],
            marker="s",
            linestyle="--",
            label=f"Bootstrap n={n}",
        )
    axis.set_xlabel("epsilon")
    axis.set_ylabel("probability the query is optimal")
    axis.set_ylim(0, 1.05)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT / "oracle_match_vs_epsilon.png", dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
