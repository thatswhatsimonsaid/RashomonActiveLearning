"""Run the Stage 7 confirmation, complexity comparison, and real-data bridge.

``--phase probe`` records wall-clock and enumeration only.
The other phases write every replication, including failures.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from experiments.study3_regression.stage6.pilot import BUDGET, DEPTH, N0
from experiments.study3_regression.stage7.datasets import ensure_real_frames, shapes
from experiments.study3_regression.stage7.engine import (
    cut_summary,
    draw_complex,
    draw_gaussian,
    initial_committee,
    json_record,
    method_rng,
    oracle_excess,
    prepare_real,
    query_once,
    run_method,
)
from experiments.study3_regression.stage7.protocol import (
    COMPLEX_NOISE,
    LEARNER_DEPTHS,
    MAX_BOOTSTRAP_QUERY_SECONDS,
    MAX_UNREAL_QUERY_SECONDS,
    N_BRIDGE_DATASETS,
    REPS_COMPLEX,
    REPS_CONFIRM,
    REPS_REAL,
    SEED_COMPLEX,
    SEED_CONFIRM,
    SEED_REAL,
    bridge_methods,
    complex_methods,
    config_dict,
    confirm_methods,
    select_by_shape,
)

OUTPUT = Path(__file__).resolve().parent / "output"
WORKERS = 4


def confirm_task(rep: int):
    started = time.perf_counter()
    try:
        data = draw_gaussian(rep)
        methods = {}
        for index, spec in enumerate(confirm_methods()):
            rng = method_rng([SEED_CONFIRM, 0, int(rep), 1, index])
            methods[spec["name"]] = json_record(run_method(spec, data, DEPTH, rng))
        return {
            "kind": "confirm",
            "rep": int(rep),
            "failed": False,
            "error": None,
            "n_columns": data["n_columns"],
            "methods": methods,
            "seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return _failed("confirm", {"rep": int(rep)}, exc, started)


def complex_task(task):
    started = time.perf_counter()
    try:
        data = draw_complex(task["noise_index"], task["rep"])
        depth = int(task["depth"])
        methods = {}
        for index, spec in enumerate(complex_methods()):
            rng = method_rng([SEED_COMPLEX, int(task["noise_index"]), int(task["rep"]), 1, depth, index])
            methods[spec["name"]] = json_record(run_method(spec, data, depth, rng))
        return {
            "kind": "complex",
            "rep": int(task["rep"]),
            "noise_index": int(task["noise_index"]),
            "phi": float(COMPLEX_NOISE[task["noise_index"]]),
            "depth": depth,
            "failed": False,
            "error": None,
            "n_columns": data["n_columns"],
            "cuts": cut_summary(data["cuts"]),
            "initial_committee": {
                "0.5": initial_committee(data, depth, 0.5),
                "1": initial_committee(data, depth, 1.0),
            },
            "oracle": oracle_excess(data, depth),
            "methods": methods,
            "seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return _failed("complex", task, exc, started)


def bridge_task(task):
    started = time.perf_counter()
    try:
        frames, errors = ensure_real_frames()
        name = task["dataset"]
        if name not in frames:
            raise RuntimeError(errors.get(name, "dataset unavailable"))
        frame = frames[name]
        features = frame.drop(columns="Y").to_numpy(dtype=float)
        response = frame["Y"].to_numpy(dtype=float)
        data = prepare_real(features, response, [SEED_REAL, int(task["dataset_index"]), int(task["rep"]), 0])
        methods = {}
        specs = bridge_methods(bool(task["bootstrap"]))
        for index, spec in enumerate(specs):
            rng = method_rng([SEED_REAL, int(task["dataset_index"]), int(task["rep"]), 1, index])
            methods[spec["name"]] = json_record(run_method(spec, data, 3, rng))
        return {
            "kind": "bridge",
            "rep": int(task["rep"]),
            "dataset": name,
            "dataset_index": int(task["dataset_index"]),
            "bootstrap": bool(task["bootstrap"]),
            "failed": False,
            "error": None,
            "n_columns": data["n_columns"],
            "n_pool": data["n_pool"],
            "n_test": data["n_test"],
            "n_rows": data["n_rows"],
            "initial_committee": {
                "0.5": initial_committee(data, 3, 0.5),
                "1": initial_committee(data, 3, 1.0),
            },
            "methods": methods,
            "seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return _failed("bridge", task, exc, started)


def _failed(kind, task, exc, started):
    payload = {
        "kind": kind,
        "failed": True,
        "error": f"{type(exc).__name__}: {exc}",
        "methods": {},
        "seconds": time.perf_counter() - started,
    }
    payload.update({key: task[key] for key in task if key in ("rep", "noise_index", "depth", "dataset", "dataset_index", "bootstrap")})
    if "noise_index" in task:
        payload["phi"] = float(COMPLEX_NOISE[task["noise_index"]])
    return payload


def _interval(values):
    sample = np.asarray(list(values), dtype=float)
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
    return _interval(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))


def _curve(record):
    if record is None or record.get("failed_at") is not None:
        return None
    values = record.get("risk") or []
    if len(values) != BUDGET + 1:
        return None
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    return np.asarray(values, dtype=float)


def _summarize_block(reps, names):
    methods = {}
    matrices = {}
    for name in names:
        rows = []
        failed = 0
        for rep in reps:
            curve = _curve(rep.get("methods", {}).get(name))
            if curve is None:
                failed += 1
                continue
            rows.append(curve)
        matrix = None if not rows else np.vstack(rows)
        matrices[name] = matrix
        methods[name] = {
            "failed_or_incomplete": failed,
            "diagnostics": _diagnostics(reps, name),
            "primary": None if matrix is None else _curve_summary(matrix),
        }
    comparisons = {}
    for name in names:
        if matrices[name] is None:
            continue
        comparisons[name] = {}
        for partner in names:
            if partner == name or matrices[partner] is None:
                continue
            left_terminal, right_terminal = [], []
            left_integrated, right_integrated = [], []
            left_rmse, right_rmse = [], []
            for rep in reps:
                left = _curve(rep.get("methods", {}).get(name))
                other = _curve(rep.get("methods", {}).get(partner))
                if left is None or other is None:
                    continue
                left_terminal.append(left[-1])
                right_terminal.append(other[-1])
                left_integrated.append(float(left.mean()))
                right_integrated.append(float(other.mean()))
                left_rmse.append(float(np.sqrt(left[-1])))
                right_rmse.append(float(np.sqrt(other[-1])))
            comparisons[name][partner] = {
                "terminal": _paired(left_terminal, right_terminal),
                "integrated": _paired(left_integrated, right_integrated),
                "terminal_rmse": _paired(left_rmse, right_rmse),
            }
    return {
        "n_reps_returned": len(reps),
        "n_reps_failed_before_methods": sum(1 for rep in reps if rep.get("failed")),
        "rep_errors": [rep.get("error") for rep in reps if rep.get("error")],
        "methods": methods,
        "comparisons": comparisons,
    }


def _curve_summary(matrix):
    pointwise = [_interval(column) for column in matrix.T]
    rmse = np.sqrt(np.maximum(matrix, 0.0))
    return {
        "pointwise_mean": [point["mean"] for point in pointwise],
        "initial": _interval(matrix[:, 0]),
        "terminal": _interval(matrix[:, -1]),
        "integrated": _interval(matrix.mean(axis=1)),
        "terminal_rmse": _interval(rmse[:, -1]),
        "integrated_rmse": _interval(rmse.mean(axis=1)),
    }


def _diagnostics(reps, name):
    fits = approximate = predictor_fits = predictor_approx = predictor_ties = 0
    draws = tie_draws = committee_queries = degenerate = sst_degenerate = counted = 0
    size_sum = signature_sum = effective_sum = seconds = 0.0
    for rep in reps:
        record = rep.get("methods", {}).get(name)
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
    return {
        "reps_with_a_record": counted,
        "acquisition_fits": fits,
        "approximate_acquisition_fits": approximate,
        "approximate_acquisition_fraction": None if fits == 0 else approximate / fits,
        "predictor_fits": predictor_fits,
        "approximate_predictor_fits": predictor_approx,
        "predictor_tie_fraction": None if predictor_fits == 0 else predictor_ties / predictor_fits,
        "bootstrap_draws": draws,
        "bootstrap_tie_fraction": None if draws == 0 else tie_draws / draws,
        "mean_committee_size": None if committee_queries == 0 else size_sum / committee_queries,
        "mean_signatures": None if committee_queries == 0 else signature_sum / committee_queries,
        "mean_effective_size": None if committee_queries == 0 else effective_sum / committee_queries,
        "mean_seconds_per_rep": None if counted == 0 else seconds / counted,
        "degenerate_queries": degenerate,
        "zero_disagreement_frequency": None if committee_queries == 0 else degenerate / committee_queries,
        "sst_degenerate_queries": sst_degenerate,
    }


def _run_pool(tasks, function, checkpoint: Path):
    done = _load_checkpoint(checkpoint)
    pending = [task for task in tasks if _key(task) not in done]
    print(f"{checkpoint.name}: {len(done)} resumed, {len(pending)} pending", flush=True)
    if not pending:
        return list(done.values())
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("a") as handle:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(function, task): task for task in pending}
            for finished, future in enumerate(as_completed(futures), start=1):
                payload = future.result()
                handle.write(json.dumps(payload) + "\n")
                handle.flush()
                done[_key_payload(payload)] = payload
                if finished % 5 == 0 or finished == len(pending):
                    print(f"  {finished}/{len(pending)}", flush=True)
    return list(done.values())


def _key(task):
    if isinstance(task, int):
        return ("confirm", task)
    if task.get("dataset"):
        return ("bridge", task["dataset"], task["rep"])
    return ("complex", task["noise_index"], task["rep"], task["depth"])


def _key_payload(payload):
    if payload["kind"] == "confirm":
        return ("confirm", payload["rep"])
    if payload["kind"] == "bridge":
        return ("bridge", payload["dataset"], payload["rep"])
    return ("complex", payload["noise_index"], payload["rep"], payload["depth"])


def _load_checkpoint(path: Path):
    found = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        found[_key_payload(payload)] = payload
    return found


def probe(path: Path):
    """Wall clock and enumeration. Risks from these fits are not stored."""
    started = time.perf_counter()
    document = {"config": config_dict(), "learner_depth_stage6": DEPTH}
    print("probe confirmation query", flush=True)
    gaussian = draw_gaussian(10**6)
    document["confirmation_query"] = {
        "unreal_e0.5": query_once(confirm_methods()[-1], gaussian, DEPTH),
        "bootstrap_rand": query_once(confirm_methods()[2], gaussian, DEPTH),
        "n_columns": gaussian["n_columns"],
    }
    print("probe one full confirmation replication", flush=True)
    one = confirm_task(10**6)
    print(f"  confirmation rep {one['seconds']:.1f}s failed {one['failed']}", flush=True)
    document["confirmation_one_rep_seconds"] = one["seconds"]
    document["confirmation_one_rep_failed"] = one["failed"]
    document["confirmation_estimated_wall_seconds"] = one["seconds"] * REPS_CONFIRM / WORKERS
    print("probe complexity curves", flush=True)
    complex_probe = []
    for depth in LEARNER_DEPTHS:
        payload = complex_task({"noise_index": 0, "rep": 10**6, "depth": depth})
        complex_probe.append(
            {
                "phi": 0.0,
                "depth": depth,
                "seconds": payload["seconds"],
                "failed": payload["failed"],
                "error": payload.get("error"),
                "n_columns": payload.get("n_columns"),
                "initial_committee": payload.get("initial_committee"),
                "cuts": payload.get("cuts"),
                "method_seconds": {
                    name: record["seconds"]
                    for name, record in payload.get("methods", {}).items()
                },
                "method_failures": {
                    name: record["failed_at"]
                    for name, record in payload.get("methods", {}).items()
                },
            }
        )
        print(f"  depth {depth}: {payload['seconds']:.1f}s failed {payload['failed']}", flush=True)
    document["complexity_phi0"] = complex_probe
    depth3 = next(row for row in complex_probe if row["depth"] == 3)
    document["complexity_estimated_wall_seconds"] = (
        depth3["seconds"] * len(COMPLEX_NOISE) * REPS_COMPLEX * len(LEARNER_DEPTHS) / WORKERS
    )
    print("probe real datasets", flush=True)
    frames, errors = ensure_real_frames()
    catalog = shapes(frames)
    for name, message in errors.items():
        catalog.append({"name": name, "n": None, "p": None, "error": message})
    eligible = select_by_shape([row for row in catalog if row.get("n")])
    document["catalog"] = catalog
    document["eligible_order"] = [row["name"] for row in eligible]
    chosen = []
    timing = []
    unreal = next(spec for spec in bridge_methods(True) if spec["name"] == "unreal_e0.5")
    historical = next(spec for spec in bridge_methods(True) if spec["name"] == "unreal_e1")
    bootstrap = next(spec for spec in bridge_methods(True) if spec["name"] == "bootstrap_rand")
    for row in eligible:
        if len(chosen) >= N_BRIDGE_DATASETS:
            break
        frame = frames[row["name"]]
        data = prepare_real(
            frame.drop(columns="Y").to_numpy(dtype=float),
            frame["Y"].to_numpy(dtype=float),
            [SEED_REAL, 10000 + len(timing), 0, 0],
        )
        entry = {
            "dataset": row["name"],
            "n": row["n"],
            "p": row["p"],
            "n_columns": data["n_columns"],
            "n_pool": data["n_pool"],
            "n_test": data["n_test"],
            "unreal_e0.5": query_once(unreal, data, 3),
            "unreal_e1": query_once(historical, data, 3),
            "bootstrap_rand": query_once(bootstrap, data, 3),
        }
        timing.append(entry)
        unreal_seconds = entry["unreal_e0.5"]["seconds"]
        usable = entry["unreal_e0.5"]["choice"] is not None and unreal_seconds <= MAX_UNREAL_QUERY_SECONDS
        boot_seconds = entry["bootstrap_rand"]["seconds"]
        boot_ok = entry["bootstrap_rand"]["choice"] is not None and boot_seconds <= MAX_BOOTSTRAP_QUERY_SECONDS
        entry["accepted"] = bool(usable)
        entry["bootstrap_accepted"] = bool(usable and boot_ok)
        print(
            f"  {row['name']}: n={row['n']} p={row['p']} "
            f"unreal {unreal_seconds:.1f}s boot {boot_seconds:.1f}s accepted {usable}",
            flush=True,
        )
        if usable:
            chosen.append(
                {
                    "dataset": row["name"],
                    "n": row["n"],
                    "p": row["p"],
                    "bootstrap": bool(boot_ok),
                    "dataset_index": len(chosen),
                }
            )
    document["bridge_timing"] = timing
    document["bridge_selected"] = chosen
    if chosen:
        slowest = max(chosen, key=lambda row: next(
            item["unreal_e0.5"]["seconds"] for item in timing if item["dataset"] == row["dataset"]
        ))
        print(f"probe one full bridge replication on {slowest['dataset']}", flush=True)
        payload = bridge_task(
            {
                "dataset": slowest["dataset"],
                "dataset_index": 10**6,
                "bootstrap": slowest["bootstrap"],
                "rep": 10**6,
            }
        )
        document["bridge_one_rep"] = {
            "dataset": slowest["dataset"],
            "seconds": payload["seconds"],
            "failed": payload["failed"],
            "error": payload.get("error"),
            "method_seconds": {
                name: record["seconds"] for name, record in payload.get("methods", {}).items()
            },
            "method_failures": {
                name: record["failed_at"] for name, record in payload.get("methods", {}).items()
            },
            "approximate_acquisition_fits": {
                name: record["approximate_fits"] for name, record in payload.get("methods", {}).items()
            },
        }
        print(f"  bridge rep {payload['seconds']:.1f}s failed {payload['failed']}", flush=True)
    document["seconds"] = time.perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2))
    print(f"wrote {path}", flush=True)
    return document


def run_confirm():
    tasks = list(range(REPS_CONFIRM))
    reps = _run_pool(tasks, confirm_task, OUTPUT / "confirmation.jsonl")
    summary = _summarize_block(reps, [spec["name"] for spec in confirm_methods()])
    _write("confirmation_summary.json", {"config": config_dict(), "summary": summary})
    _plot_confirm(summary, OUTPUT / "confirmation_curves.png")
    return summary


def run_complex():
    tasks = [
        {"noise_index": noise, "rep": rep, "depth": depth}
        for noise in range(len(COMPLEX_NOISE))
        for rep in range(REPS_COMPLEX)
        for depth in LEARNER_DEPTHS
    ]
    reps = _run_pool(tasks, complex_task, OUTPUT / "complexity.jsonl")
    names = [spec["name"] for spec in complex_methods()]
    cells = {}
    for noise, phi in enumerate(COMPLEX_NOISE):
        for depth in LEARNER_DEPTHS:
            block = [
                rep
                for rep in reps
                if rep.get("noise_index") == noise and rep.get("depth") == depth
            ]
            cells[f"phi_{phi:g}_depth_{depth}"] = _summarize_block(block, names)
            cells[f"phi_{phi:g}_depth_{depth}"]["phi"] = phi
            cells[f"phi_{phi:g}_depth_{depth}"]["depth"] = depth
            cells[f"phi_{phi:g}_depth_{depth}"]["diagnostics_extra"] = _complex_extra(block)
    interactions = {}
    for noise, phi in enumerate(COMPLEX_NOISE):
        interactions[f"phi_{phi:g}"] = _depth_interaction(reps, noise)
    _write(
        "complexity_summary.json",
        {"config": config_dict(), "cells": cells, "depth_interaction": interactions},
    )
    _plot_complex(cells, OUTPUT / "complexity_curves.png")
    return cells


def _complex_extra(reps):
    cuts = [rep.get("cuts") for rep in reps if rep.get("cuts")]
    oracles = [rep.get("oracle") for rep in reps if rep.get("oracle")]
    initial = [rep.get("initial_committee") for rep in reps if rep.get("initial_committee")]
    return {
        "n": len(reps),
        "min_abs_cut_mean": _mean([row["min_abs_cut_on_signal"] for row in cuts]),
        "fraction_exact_zero_cut": _mean([row["any_cut_exactly_zero"] for row in cuts]),
        "oracle_excess_mean": _mean([row.get("risk") for row in oracles]),
        "oracle_exact_fraction": _mean([row.get("exact") for row in oracles]),
        "initial_committee_e0.5": _committee_average(initial, "0.5"),
        "initial_committee_e1": _committee_average(initial, "1"),
    }


def _committee_average(rows, key):
    sizes, signatures, exact, seconds = [], [], [], []
    for row in rows:
        block = row.get(key) or {}
        sizes.append(block.get("size"))
        signatures.append(block.get("signatures"))
        exact.append(block.get("exact"))
        seconds.append(block.get("seconds"))
    return {
        "mean_size": _mean(sizes),
        "mean_signatures": _mean(signatures),
        "exact_fraction": _mean(exact),
        "mean_seconds": _mean(seconds),
    }


def _mean(values):
    finite = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)):
            finite.append(float(bool(value)))
            continue
        if np.isfinite(value):
            finite.append(float(value))
    if not finite:
        return None
    return float(np.mean(finite))


def _depth_interaction(reps, noise_index):
    """(UNREAL - randomized bootstrap at depth 3) minus the same gap at depth 2.

    Negative means the depth-3 learner improved UNREAL's gap against bootstrap.
    """
    by_rep = {}
    for rep in reps:
        if rep.get("noise_index") != noise_index:
            continue
        by_rep.setdefault(rep.get("rep"), {})[rep.get("depth")] = rep
    terminal, integrated = [], []
    for pair in by_rep.values():
        if 2 not in pair or 3 not in pair:
            continue
        gaps = []
        for depth in (2, 3):
            left = _curve(pair[depth].get("methods", {}).get("unreal_e0.5"))
            right = _curve(pair[depth].get("methods", {}).get("bootstrap_rand"))
            if left is None or right is None:
                gaps = None
                break
            gaps.append((left, right))
        if not gaps:
            continue
        shallow, deep = gaps
        terminal.append((deep[0][-1] - deep[1][-1]) - (shallow[0][-1] - shallow[1][-1]))
        integrated.append(
            (float(deep[0].mean()) - float(deep[1].mean()))
            - (float(shallow[0].mean()) - float(shallow[1].mean()))
        )
    return {"terminal": _interval(terminal), "integrated": _interval(integrated)}


def run_bridge():
    feasibility = json.loads((OUTPUT / "feasibility.json").read_text())
    selected = feasibility["bridge_selected"]
    if not selected:
        raise RuntimeError("the feasibility probe accepted no real dataset")
    tasks = [
        {
            "dataset": row["dataset"],
            "dataset_index": row["dataset_index"],
            "bootstrap": row["bootstrap"],
            "rep": rep,
        }
        for row in selected
        for rep in range(REPS_REAL)
    ]
    reps = _run_pool(tasks, bridge_task, OUTPUT / "bridge.jsonl")
    blocks = {}
    for row in selected:
        subset = [rep for rep in reps if rep.get("dataset") == row["dataset"]]
        names = [spec["name"] for spec in bridge_methods(row["bootstrap"])]
        blocks[row["dataset"]] = _summarize_block(subset, names)
        blocks[row["dataset"]]["meta"] = row
        blocks[row["dataset"]]["initial_committee"] = _bridge_committees(subset)
    _write("bridge_summary.json", {"config": config_dict(), "datasets": blocks})
    _plot_bridge(blocks, OUTPUT / "bridge_curves.png")
    return blocks


def _bridge_committees(reps):
    rows = [rep.get("initial_committee") for rep in reps if rep.get("initial_committee")]
    return {
        "0.5": _committee_average(rows, "0.5"),
        "1": _committee_average(rows, "1"),
    }


def _write(name, payload):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    path.write_text(json.dumps(payload))
    print(f"wrote {path}", flush=True)


def _plot_confirm(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.arange(N0, N0 + BUDGET + 1)
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    for name, block in summary["methods"].items():
        primary = block["primary"]
        if primary is None:
            continue
        axis.plot(labels, primary["pointwise_mean"], label=name, linewidth=1.6)
    axis.set_xlabel("labeled sample size")
    axis.set_ylabel("excess risk")
    axis.set_title("Gaussian-noise confirmation, independent seeds")
    axis.grid(True, alpha=0.3)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_complex(cells, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.arange(N0, N0 + BUDGET + 1)
    figure, axes = plt.subplots(len(COMPLEX_NOISE), len(LEARNER_DEPTHS), figsize=(8.4, 10.5), sharex=True)
    for row, phi in enumerate(COMPLEX_NOISE):
        for column, depth in enumerate(LEARNER_DEPTHS):
            axis = axes[row, column]
            block = cells[f"phi_{phi:g}_depth_{depth}"]
            for name, method in block["methods"].items():
                primary = method["primary"]
                if primary is None:
                    continue
                axis.plot(labels, primary["pointwise_mean"], label=name, linewidth=1.3)
            axis.set_title(f"φ = {phi:g}, depth {depth}")
            axis.grid(True, alpha=0.3)
            if row == len(COMPLEX_NOISE) - 1:
                axis.set_xlabel("labeled sample size")
            if column == 0:
                axis.set_ylabel("excess risk")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=5, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_bridge(blocks, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.arange(N0, N0 + BUDGET + 1)
    names = list(blocks)
    figure, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 4.2), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for axis, name in zip(axes, names):
        for method, block in blocks[name]["methods"].items():
            primary = block["primary"]
            if primary is None:
                continue
            axis.plot(labels, primary["pointwise_mean"], label=method, linewidth=1.3)
        axis.set_title(name)
        axis.set_xlabel("labeled sample size")
        axis.set_ylabel("test MSE")
        axis.grid(True, alpha=0.3)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("probe", "confirm", "complex", "bridge", "all"), default="all")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("probe", "all"):
        probe(OUTPUT / "feasibility.json")
    if args.phase in ("confirm", "all"):
        run_confirm()
    if args.phase in ("complex", "all"):
        run_complex()
    if args.phase in ("bridge", "all"):
        run_bridge()


if __name__ == "__main__":
    main()
