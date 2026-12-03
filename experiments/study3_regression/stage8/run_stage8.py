"""Run Stage 8 diagnostics and the frozen learning curves.

Phases: diagnostic, curves, epsilon, summarize.
Checkpoint jsonl files are append-only. A finished key is not rerun.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from experiments.study3_regression.stage8.curves import (
    CURVE_METHODS,
    curve_tasks,
    epsilon_tasks,
    run_task,
)
from experiments.study3_regression.stage8.data import DGPS
from experiments.study3_regression.stage8.diagnostic import diagnostic_tasks, run_diagnostic_rep
from experiments.study3_regression.stage8.protocol import config_dict
from experiments.study3_regression.stage8.stats import interval, paired

OUTPUT = Path(__file__).resolve().parent / "output"
WORKERS = 4


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _load_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def _key_diagnostic(row):
    return (row.get("dgp"), row.get("rep"))


def _key_curve(row):
    return (row.get("dgp"), row.get("rep"))


def _key_epsilon(row):
    return (row.get("epsilon"), row.get("rep"))


def _run_pool(tasks, worker, path, key_fn):
    done = {_key_of(row, key_fn) for row in _load_jsonl(path)}
    pending = [task for task in tasks if _key_of(task_to_stub(task), key_fn) not in done]
    if not pending:
        print(f"{path.name}: nothing pending", flush=True)
        return
    print(f"{path.name}: {len(pending)} pending", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(worker, task): task for task in pending}
        finished = 0
        for future in as_completed(futures):
            row = future.result()
            _append(path, row)
            finished += 1
            if finished % 5 == 0 or finished == len(pending):
                print(
                    f"{path.name}: {finished}/{len(pending)} "
                    f"in {time.perf_counter() - started:.1f}s",
                    flush=True,
                )


def _key_of(row, key_fn):
    return key_fn(row)


def task_to_stub(task):
    if "phase" not in task:
        name = DGPS[task["dgp_index"]]["name"]
        return {"dgp": name, "rep": task["rep"]}
    if task["phase"] == "curves":
        return {"dgp": DGPS[task["dgp_index"]]["name"], "rep": task["rep"]}
    return {"epsilon": task["epsilon"], "rep": task["rep"]}


def _diagnostic_summary(rows):
    summary = {}
    for name in [item["name"] for item in DGPS]:
        block = [row for row in rows if row.get("dgp") == name and not row.get("failed")]
        failed = [row for row in rows if row.get("dgp") == name and row.get("failed")]
        methods = {}
        if block:
            names = sorted(block[0]["methods"])
            for method in names:
                methods[method] = {
                    "spearman_realized": interval(
                        row["methods"][method]["spearman_realized"] for row in block
                    ),
                    "spearman_expected": interval(
                        row["methods"][method]["spearman_expected"] for row in block
                    ),
                    "regret_realized": interval(
                        row["methods"][method]["regret_realized"] for row in block
                    ),
                    "regret_expected": interval(
                        row["methods"][method]["regret_expected"] for row in block
                    ),
                    "informative_rate": interval(
                        1.0 if row["methods"][method]["informative"] else 0.0 for row in block
                    ),
                    "top1_rate": interval(
                        1.0 if row["methods"][method]["top1_realized"] else 0.0 for row in block
                    ),
                    "reduction_realized": interval(
                        row["methods"][method]["reduction_realized"] for row in block
                    ),
                    "best_reduction_realized": interval(
                        row["methods"][method]["best_reduction_realized"] for row in block
                    ),
                }
        summary[name] = {
            "returned": len(block),
            "failed": len(failed),
            "errors": [row.get("error") for row in failed],
            "initial_excess": interval(row["initial_excess"] for row in block),
            "sigma2": interval(row["sigma2"] for row in block if row.get("sigma2") is not None),
            "degenerate_sigma_rate": interval(
                1.0 if row.get("degenerate_sigma") else 0.0 for row in block
            ),
            "ivr_equals_unreal_rate": interval(
                1.0 if row.get("ivr_equals_unreal") else 0.0 for row in block
            ),
            "committee_size": interval(row["committee_size"] for row in block),
            "signatures": interval(row["signatures"] for row in block),
            "score_seconds": interval(row["score_seconds"] for row in block),
            "oracle_seconds": interval(row["oracle_seconds"] for row in block),
            "rashomon_exact_rate": interval(
                1.0 if row.get("rashomon_exact") else 0.0 for row in block
            ),
            "methods": methods,
        }
    return summary


def _complete(record):
    risk = record.get("risk") or []
    if record.get("failed_at") is not None:
        return None
    if any(value is None for value in risk):
        return None
    return np.asarray(risk, dtype=float)


def _curve_summary(rows):
    summary = {}
    method_names = [spec["name"] for spec in CURVE_METHODS]
    for name in [item["name"] for item in DGPS]:
        block = [row for row in rows if row.get("dgp") == name and row.get("methods")]
        methods = {}
        for method in method_names:
            curves = []
            failed = 0
            disagreements = []
            fallbacks = []
            sizes = []
            for row in block:
                record = row["methods"].get(method)
                if record is None:
                    failed += 1
                    continue
                curve = _complete(record)
                if curve is None:
                    failed += 1
                    continue
                curves.append(curve)
                queries = max(int(record.get("committee_queries") or 0), 1)
                disagreements.append(float(record.get("ivr_disagreements") or 0) / queries)
                fallbacks.append(float(record.get("sigma_fallbacks") or 0) / queries)
                if record.get("committee_queries"):
                    sizes.append(record["committee_size_sum"] / record["committee_queries"])
            if not curves:
                methods[method] = {"n": 0, "failed": failed}
                continue
            matrix = np.vstack(curves)
            methods[method] = {
                "n": int(matrix.shape[0]),
                "failed": failed,
                "terminal": interval(matrix[:, -1]),
                "integrated": interval(matrix.mean(axis=1)),
                "initial": interval(matrix[:, 0]),
                "mean_curve": matrix.mean(axis=0).tolist(),
                "sigma_fallback_rate": interval(fallbacks),
                "ivr_disagreement_rate": interval(disagreements),
                "committee_size": interval(sizes) if sizes else None,
            }
        paired_out = {}
        for method in method_names:
            paired_out[method] = {}
            for baseline in ("bootstrap_rand", "unreal", "rf_qbc", "passive", "ivr_bootstrap"):
                if method == baseline:
                    continue
                left, right = _pair_curves(block, method, baseline)
                if left is None:
                    continue
                paired_out[method][baseline] = {
                    "terminal": paired(left[:, -1], right[:, -1]),
                    "integrated": paired(left.mean(axis=1), right.mean(axis=1)),
                }
        summary[name] = {"methods": methods, "paired": paired_out}
    return summary


def _pair_curves(block, left_name, right_name):
    left_rows = []
    right_rows = []
    for row in block:
        left = _complete(row["methods"].get(left_name) or {})
        right = _complete(row["methods"].get(right_name) or {})
        if left is None or right is None:
            continue
        left_rows.append(left)
        right_rows.append(right)
    if not left_rows:
        return None, None
    return np.vstack(left_rows), np.vstack(right_rows)


def _epsilon_summary(rows):
    summary = {}
    for epsilon in sorted({row.get("epsilon") for row in rows if row.get("epsilon") is not None}):
        block = [row for row in rows if row.get("epsilon") == epsilon and row.get("methods")]
        methods = {}
        for row in block:
            for name, record in row["methods"].items():
                methods.setdefault(name, []).append(record)
        entry = {}
        stored = {}
        for name, records in methods.items():
            curves = [curve for curve in (_complete(record) for record in records) if curve is not None]
            if not curves:
                entry[name] = {"n": 0}
                continue
            matrix = np.vstack(curves)
            stored[name] = matrix
            entry[name] = {
                "n": int(matrix.shape[0]),
                "terminal": interval(matrix[:, -1]),
                "integrated": interval(matrix.mean(axis=1)),
                "committee_size": interval(
                    record["committee_size_sum"] / record["committee_queries"]
                    for record in records
                    if record.get("committee_queries")
                ),
                "sigma_fallback_rate": interval(
                    (record.get("sigma_fallbacks") or 0) / max(record.get("committee_queries") or 1, 1)
                    for record in records
                ),
                "ivr_disagreement_rate": interval(
                    (record.get("ivr_disagreements") or 0) / max(record.get("committee_queries") or 1, 1)
                    for record in records
                ),
                "approximate_fraction": interval(
                    (record.get("approximate_fits") or 0) / max(record.get("acquisition_fits") or 1, 1)
                    for record in records
                ),
            }
        unreal_name = next((name for name in stored if name.startswith("unreal")), None)
        ivr_name = next((name for name in stored if name.startswith("ivr")), None)
        if unreal_name and ivr_name and stored[unreal_name].shape[0] == stored[ivr_name].shape[0]:
            entry["paired_ivr_minus_unreal"] = {
                "terminal": paired(stored[ivr_name][:, -1], stored[unreal_name][:, -1]),
                "integrated": paired(
                    stored[ivr_name].mean(axis=1), stored[unreal_name].mean(axis=1)
                ),
            }
        summary[str(epsilon)] = entry
    return summary


def _plot_curves(summary, path):
    names = [item["name"] for item in DGPS]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, name in zip(axes.ravel(), names):
        methods = summary[name]["methods"]
        for method, payload in methods.items():
            curve = payload.get("mean_curve")
            if not curve:
                continue
            axis.plot(range(len(curve)), curve, label=method, linewidth=1.2)
        axis.set_title(name)
        axis.set_xlabel("labels acquired")
        axis.set_ylabel("excess risk")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=5, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("diagnostic", "curves", "epsilon", "summarize", "all"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _write(OUTPUT / "config.json", config_dict())
    phase = args.phase
    if phase in ("diagnostic", "all"):
        _run_pool(
            diagnostic_tasks(),
            run_diagnostic_rep,
            OUTPUT / "diagnostic.jsonl",
            _key_diagnostic,
        )
    if phase in ("curves", "all"):
        _run_pool(curve_tasks(), run_task, OUTPUT / "curves.jsonl", _key_curve)
    if phase in ("epsilon", "all"):
        _run_pool(epsilon_tasks(), run_task, OUTPUT / "epsilon.jsonl", _key_epsilon)
    if phase in ("diagnostic", "summarize", "all"):
        rows = _load_jsonl(OUTPUT / "diagnostic.jsonl")
        if rows:
            _write(OUTPUT / "diagnostic_summary.json", _diagnostic_summary(rows))
    if phase in ("curves", "summarize", "all"):
        rows = _load_jsonl(OUTPUT / "curves.jsonl")
        if rows:
            summary = _curve_summary(rows)
            _write(OUTPUT / "curves_summary.json", summary)
            _plot_curves(summary, OUTPUT / "curves.png")
    if phase in ("epsilon", "summarize", "all"):
        rows = _load_jsonl(OUTPUT / "epsilon.jsonl")
        if rows:
            _write(OUTPUT / "epsilon_summary.json", _epsilon_summary(rows))
    print("stage 8 phase complete", phase, flush=True)


if __name__ == "__main__":
    main()
