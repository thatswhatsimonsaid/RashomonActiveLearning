"""Run the Stage 6 pilot and write the machine-readable summary.

Risk summaries use only replications whose curve is complete and finite.
Failed replications stay in the file and in the failure counts. An interval
that contains zero is reported as such and is not called equivalence.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from experiments.study3_regression.stage6.pilot import (
    BETAS,
    BUDGET,
    DGPS,
    EPSILONS,
    REPS,
    config_dict,
    feasibility_probe,
    method_specs,
    run_replicate,
)

OUTPUT = Path(__file__).resolve().parent / "output"
FOCAL_BASELINES = ("bootstrap_rand", "rf_qbc", "bootstrap_det", "passive")


def _complete(record):
    if record.get("failed_at") is not None:
        return None
    values = record.get("risk") or []
    if len(values) != BUDGET + 1:
        return None
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    return np.asarray(values, dtype=float)


def _complete_averaged(record):
    if record.get("failed_at") is not None:
        return None
    values = record.get("risk_averaged") or []
    if len(values) != BUDGET + 1:
        return None
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    return np.asarray(values, dtype=float)


def _interval(values):
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    n = int(sample.size)
    if n == 0:
        return {"n": 0, "mean": None, "low": None, "high": None, "contains_zero": None}
    mean = float(sample.mean())
    if n < 2:
        return {"n": n, "mean": mean, "low": None, "high": None, "contains_zero": None}
    scale = float(student_t.ppf(0.975, n - 1) * sample.std(ddof=1) / np.sqrt(n))
    low = mean - scale
    high = mean + scale
    return {
        "n": n,
        "mean": mean,
        "low": low,
        "high": high,
        "contains_zero": bool(low <= 0.0 <= high),
    }


def _paired(left, right):
    """left minus right. Negative means left has the smaller excess risk."""
    diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return _interval(diff)


def _stack(reps, name, averaged=False):
    rows = []
    failed = 0
    for rep in reps:
        record = rep["methods"].get(name)
        if record is None:
            failed += 1
            continue
        curve = _complete_averaged(record) if averaged else _complete(record)
        if curve is None:
            failed += 1
            continue
        rows.append(curve)
    if not rows:
        return None, failed
    return np.vstack(rows), failed


def _curve_summary(matrix):
    pointwise = []
    for column in matrix.T:
        pointwise.append(_interval(column))
    integrated = matrix.mean(axis=1)
    return {
        "pointwise": pointwise,
        "initial": _interval(matrix[:, 0]),
        "terminal": _interval(matrix[:, -1]),
        "integrated": _interval(integrated),
    }


def _diagnostics(reps, name):
    fits = approximate = predictor_fits = predictor_approx = 0
    ties = predictor_ties = draws = tie_draws = 0
    size_sum = signature_sum = effective_sum = seconds = 0.0
    committee_queries = degenerate = sst_degenerate = 0
    counted = 0
    for rep in reps:
        record = rep["methods"].get(name)
        if record is None:
            continue
        counted += 1
        fits += record["acquisition_fits"]
        approximate += record["approximate_fits"]
        predictor_fits += record["predictor_fits"]
        predictor_approx += record["predictor_approximate"]
        predictor_ties += record["predictor_ties"]
        draws += record["bootstrap_draws"]
        tie_draws += record["bootstrap_tie_draws"]
        size_sum += record["committee_size_sum"]
        signature_sum += record["signature_sum"]
        effective_sum += record["effective_sum"]
        seconds += record["seconds"]
        committee_queries += record["committee_queries"]
        degenerate += record["degenerate_queries"]
        sst_degenerate += record["sst_degenerate_queries"]
        ties += record["predictor_ties"]
    return {
        "reps_with_a_record": counted,
        "acquisition_fits": fits,
        "approximate_acquisition_fits": approximate,
        "approximate_acquisition_fraction": None if fits == 0 else approximate / fits,
        "predictor_fits": predictor_fits,
        "approximate_predictor_fits": predictor_approx,
        "predictor_tie_fits": predictor_ties,
        "predictor_tie_fraction": None if predictor_fits == 0 else predictor_ties / predictor_fits,
        "bootstrap_draws": draws,
        "bootstrap_tie_draws": tie_draws,
        "bootstrap_tie_fraction": None if draws == 0 else tie_draws / draws,
        "mean_committee_size": None if committee_queries == 0 else size_sum / committee_queries,
        "mean_signatures": None if committee_queries == 0 else signature_sum / committee_queries,
        "mean_effective_size": None if committee_queries == 0 else effective_sum / committee_queries,
        "mean_seconds_per_rep": None if counted == 0 else seconds / counted,
        "degenerate_queries": degenerate,
        "sst_degenerate_queries": sst_degenerate,
    }


def _mechanism_summary(reps):
    summary = {}
    for epsilon in EPSILONS:
        key = f"{epsilon:g}"
        beta_rows = {f"{beta:g}": [] for beta in BETAS}
        sizes = []
        for rep in reps:
            block = rep.get("mechanism", {}).get(key)
            if not block or block.get("failed"):
                continue
            sizes.append(block["size"])
            for beta, row in block["betas"].items():
                beta_rows[beta].append(row)
        beta_summary = {}
        unreal_risk = [row["one_step_risk"] for row in beta_rows["0"] if row["one_step_risk"] is not None]
        for beta, rows in beta_rows.items():
            if not rows:
                continue
            risks = [row["one_step_risk"] for row in rows if row["one_step_risk"] is not None]
            paired = None
            if beta != "0" and len(risks) == len(unreal_risk) and risks:
                paired = _paired(risks, unreal_risk)
            beta_summary[beta] = {
                "n": len(rows),
                "mean_effective_size": float(np.mean([row["effective_size"] for row in rows])),
                "mean_signatures": float(np.mean([row["signatures"] for row in rows])),
                "mean_optimal_mass": float(np.mean([row["optimal_mass"] for row in rows])),
                "mean_worse_half_mass": float(np.mean([row["worse_half_mass"] for row in rows])),
                "mean_max_weight": float(np.mean([row["max_weight"] for row in rows])),
                "query_changed_fraction": float(np.mean([row["query_changed"] for row in rows])),
                "mean_variance_spearman_vs_unreal": _mean_optional(
                    [row["variance_spearman_vs_unreal"] for row in rows]
                ),
                "one_step_minus_unreal": paired,
            }
        summary[key] = {
            "mean_committee_size": None if not sizes else float(np.mean(sizes)),
            "betas": beta_summary,
        }
    return summary


def _mean_optional(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return None
    return float(np.mean(finite))


def _initial_mismatch(reps, names):
    mismatch = 0.0
    compared = 0
    for rep in reps:
        initials = []
        for name in names:
            record = rep["methods"].get(name)
            curve = None if record is None else _complete(record)
            if curve is not None:
                initials.append(curve[0])
        if len(initials) >= 2:
            mismatch = max(mismatch, float(np.max(initials) - np.min(initials)))
            compared += 1
    return {"reps": compared, "max_abs_gap": mismatch}


def _advantage(comparisons):
    """Apply the prespecified rule. Does not rank betas."""
    hits = []
    for name, baselines in comparisons.items():
        if not name.startswith("breal") and not name.startswith("unreal"):
            continue
        for baseline, dgps in baselines.items():
            if baseline not in ("bootstrap_rand", "rf_qbc"):
                continue
            favorable = []
            for dgp, metrics in dgps.items():
                terminal = metrics["terminal"]
                integrated = metrics["integrated"]
                terminal_below = (
                    terminal["low"] is not None and terminal["high"] is not None and terminal["high"] < 0
                )
                integrated_below = (
                    integrated["low"] is not None
                    and integrated["high"] is not None
                    and integrated["high"] < 0
                )
                if terminal_below and integrated_below:
                    favorable.append(dgp)
            if len(favorable) > 1:
                hits.append({"method": name, "baseline": baseline, "dgps": favorable})
    return hits


def summarize(replicates):
    names = [spec["name"] for spec in method_specs()]
    by_dgp = {dgp["name"]: [] for dgp in DGPS}
    for rep in replicates:
        by_dgp[rep["dgp"]].append(rep)
    dgps = {}
    all_comparisons = {}
    for dgp_name, reps in by_dgp.items():
        methods = {}
        matrices = {}
        averaged = {}
        for name in names:
            matrix, failed = _stack(reps, name, averaged=False)
            avg_matrix, _avg_failed = _stack(reps, name, averaged=True)
            matrices[name] = matrix
            averaged[name] = avg_matrix
            methods[name] = {
                "failed_or_incomplete": failed,
                "diagnostics": _diagnostics(reps, name),
                "primary": None if matrix is None else _curve_summary(matrix),
                "averaged_final_trees": None if avg_matrix is None else _curve_summary(avg_matrix),
            }
        comparisons = {}
        for name in names:
            if matrices[name] is None:
                continue
            if not (name.startswith("unreal") or name.startswith("breal")):
                continue
            comparisons[name] = {}
            partners = list(FOCAL_BASELINES)
            if name.startswith("breal"):
                epsilon = name.split("_e", 1)[1].split("_b", 1)[0]
                partners.append(f"unreal_e{epsilon}")
            for partner in partners:
                if matrices.get(partner) is None:
                    continue
                left_index = []
                right_terminal = []
                right_integrated = []
                left_terminal = []
                left_integrated = []
                for rep in reps:
                    left = _complete(rep["methods"].get(name, {}))
                    other = _complete(rep["methods"].get(partner, {}))
                    if left is None or other is None:
                        continue
                    left_index.append(True)
                    left_terminal.append(left[-1])
                    left_integrated.append(float(left.mean()))
                    right_terminal.append(other[-1])
                    right_integrated.append(float(other.mean()))
                comparisons[name][partner] = {
                    "terminal": _paired(left_terminal, right_terminal),
                    "integrated": _paired(left_integrated, right_integrated),
                }
            all_comparisons.setdefault(name, {})
            for partner, metrics in comparisons[name].items():
                all_comparisons[name].setdefault(partner, {})
                all_comparisons[name][partner][dgp_name] = metrics
        secondary = {}
        for name in names:
            gaps = []
            for rep in reps:
                primary = _complete(rep["methods"].get(name, {}))
                alternative = _complete_averaged(rep["methods"].get(name, {}))
                if primary is None or alternative is None:
                    continue
                gaps.append(alternative[-1] - primary[-1])
            secondary[name] = _interval(gaps)
        dgps[dgp_name] = {
            "n_reps_returned": len(reps),
            "n_reps_failed_before_methods": sum(1 for rep in reps if rep["failed"]),
            "rep_errors": [rep["error"] for rep in reps if rep["error"]],
            "initial_predictor_mismatch": _initial_mismatch(reps, names),
            "mean_columns": _mean_optional([rep["n_columns"] for rep in reps]),
            "methods": methods,
            "comparisons": comparisons,
            "averaged_minus_tiebroken_terminal": secondary,
            "mechanism": _mechanism_summary(reps),
        }
    return {
        "dgps": dgps,
        "advantage_hits": _advantage(all_comparisons),
    }


def _plot(summary, path):
    show = [
        "passive",
        "rf_qbc",
        "bootstrap_det",
        "bootstrap_rand",
        "igs",
        "unreal_e0.2",
        "unreal_e1",
        "breal_e1_b10",
        "breal_e1_b50",
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    labels = np.arange(20, 20 + BUDGET + 1)
    for axis, dgp in zip(axes.ravel(), DGPS):
        block = summary["dgps"][dgp["name"]]["methods"]
        for name in show:
            primary = block[name]["primary"]
            if primary is None:
                continue
            means = [point["mean"] for point in primary["pointwise"]]
            axis.plot(labels, means, label=name, linewidth=1.4)
        axis.set_title(dgp["name"])
        axis.set_xlabel("labeled sample size")
        axis.set_ylabel("excess risk")
        axis.grid(True, alpha=0.3)
    handles, labels_legend = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels_legend, loc="upper center", ncol=5, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _curves_payload(replicates):
    """Full curves, so a reader can recompute every interval."""
    payload = {}
    for rep in replicates:
        dgp_payload = payload.setdefault(rep["dgp"], {})
        for name, record in rep["methods"].items():
            slot = dgp_payload.setdefault(name, [])
            slot.append(
                {
                    "rep": rep["rep"],
                    "risk": record["risk"],
                    "risk_averaged": record["risk_averaged"],
                    "failed_at": record["failed_at"],
                    "error": record["error"],
                }
            )
    return payload


def main():
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("feasibility", flush=True)
    probes = feasibility_probe()
    for probe in probes:
        print(
            f"  depth {probe['depth']}: size {probe['size']} exact {probe['exact']} "
            f"{probe['seconds']:.3f}s",
            flush=True,
        )
    tasks = [{"dgp_index": index, "rep": rep} for index, _dgp in enumerate(DGPS) for rep in range(REPS)]
    replicates = []
    workers = 4
    print(f"pilot {len(tasks)} replications on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_replicate, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), start=1):
            replicates.append(future.result())
            if done % 4 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - started
                print(f"  {done}/{len(tasks)} in {elapsed:.0f}s", flush=True)
    checkpoint = OUTPUT / "stage6_curves_checkpoint.json"
    checkpoint.write_text(json.dumps(_curves_payload(replicates)))
    summary = summarize(replicates)
    document = {
        "config": config_dict(),
        "feasibility": probes,
        "summary": summary,
        "curves": _curves_payload(replicates),
        "mechanisms": [
            {"dgp": rep["dgp"], "rep": rep["rep"], "mechanism": rep["mechanism"], "error": rep["error"]}
            for rep in replicates
        ],
        "seconds": time.perf_counter() - started,
    }
    destination = OUTPUT / "stage6_summary.json"
    destination.write_text(json.dumps(document))
    checkpoint.unlink(missing_ok=True)
    _plot(summary, OUTPUT / "learning_curves.png")
    print("advantage hits", summary["advantage_hits"], flush=True)
    print(f"wrote {destination} in {document['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
