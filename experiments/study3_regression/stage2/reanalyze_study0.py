"""Available-case reanalysis of Study 0 pickles. Does not rewrite them.

A horizon of k additional labels is rmse_history[k]. Index 0 is the
model fit on the initial 20 rows, before any query. A pair is eligible
when both method files exist. It is observed when both histories are
long enough. Missingness is reported and is not treated as a zero.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split

DATASETS = [
    "airquality",
    "yacht",
    "sync",
    "enb-cool",
    "concrete-slump",
    "enb-heat",
    "servo",
    "optical",
    "real-estate",
    "autompg",
    "concrete",
    "concrete-flow",
    "cps",
    "no2",
    "concrete-cs",
    "pm10",
    "Synthetic_Regression_Baseline",
    "Synthetic_Regression_Phi_05",
    "Synthetic_Regression_Phi_10",
    "Synthetic_Regression_Alpha_25",
    "Synthetic_Regression_Alpha_50",
    "Synthetic_Regression_Phi_25",
    "Synthetic_Regression_Phi_45",
    "Synthetic_Regression_Alpha_100",
    "Synthetic_Regression_Alpha_75",
]

METHODS = {
    "M1": "Random",
    "M3": "QBC-RF sqrt",
    "M4": "QBC-RF all features",
    "M5": "UNREAL",
}
HORIZONS = (10, 20, 50)
SEEDS = range(25)
T_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
}


def expected_length(frame, seed):
    pool_x, _test_x, pool_y, _test_y = train_test_split(
        frame.drop(columns="Y"), frame["Y"], test_size=0.2, random_state=seed
    )
    n_initial = 20 if 20 < len(pool_y) else len(pool_y) // 2
    return len(pool_y) - n_initial + 1


def load_curve(path):
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            result = pickle.load(handle)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}
    history = list(getattr(result, "rmse_history", []) or [])
    return {"length": len(history), "rmse": history}


def paired(unreal, other):
    differences = [left - right for left, right in zip(unreal, other)]
    count = len(differences)
    if count == 0:
        return {"n": 0}
    mean = sum(differences) / count
    wins = sum(value < -1e-12 for value in differences)
    losses = sum(value > 1e-12 for value in differences)
    summary = {
        "n": count,
        "mean_difference": mean,
        "unreal_lower_rmse": wins,
        "unreal_higher_rmse": losses,
        "ties": count - wins - losses,
    }
    if count >= 2:
        variance = sum((value - mean) ** 2 for value in differences) / (count - 1)
        standard_error = math.sqrt(variance / count)
        critical = T_975[count - 1]
        summary["ci95"] = [mean - critical * standard_error, mean + critical * standard_error]
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pandas as pd
    # Pickles point at SimulationResult. Importing the module registers that class.
    import src.utils.learning_procedure  # noqa: F401

    report = []
    for dataset in DATASETS:
        frame = pickle.load(open(args.data / f"{dataset}.pkl", "rb")).dropna()
        curves = {method: [] for method in METHODS}
        expected = []
        for seed in SEEDS:
            expected.append(expected_length(frame, seed))
            for method in METHODS:
                path = args.results / dataset / method / f"{method}_S{seed}.pkl"
                loaded = load_curve(path)
                curves[method].append(loaded)
        dataset_rows = {"dataset": dataset, "methods": {}, "comparisons": []}
        for method, label in METHODS.items():
            lengths = []
            missing = 0
            errors = 0
            complete = 0
            reached = {horizon: 0 for horizon in HORIZONS}
            for seed, loaded in enumerate(curves[method]):
                if loaded is None:
                    missing += 1
                    continue
                if "error" in loaded:
                    errors += 1
                    continue
                lengths.append(loaded["length"])
                if loaded["length"] == expected[seed]:
                    complete += 1
                for horizon in HORIZONS:
                    if loaded["length"] > horizon:
                        reached[horizon] += 1
            dataset_rows["methods"][method] = {
                "label": label,
                "missing_files": missing,
                "unreadable": errors,
                "observed_files": len(lengths),
                "complete_curves": complete,
                "reached": reached,
                "first_error": next((item.get("error") for item in curves[method] if item and "error" in item), None),
            }
        for baseline in ("M1", "M3", "M4"):
            for horizon in HORIZONS:
                unreal_values = []
                other_values = []
                files_both = 0
                too_short = 0
                for seed in SEEDS:
                    left = curves["M5"][seed]
                    right = curves[baseline][seed]
                    if left is None or right is None or "error" in left or "error" in right:
                        continue
                    files_both += 1
                    if left["length"] <= horizon or right["length"] <= horizon:
                        too_short += 1
                        continue
                    unreal_values.append(left["rmse"][horizon])
                    other_values.append(right["rmse"][horizon])
                summary = paired(unreal_values, other_values)
                summary.update(
                    {
                        "baseline": baseline,
                        "horizon": horizon,
                        "files_both_present": files_both,
                        "present_but_short": too_short,
                        "seeds_requested": 25,
                    }
                )
                dataset_rows["comparisons"].append(summary)
        report.append(dataset_rows)
        print(dataset, flush=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
