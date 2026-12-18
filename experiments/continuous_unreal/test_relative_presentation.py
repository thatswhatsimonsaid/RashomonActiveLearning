"""The relative slides reverse the stored difference and leave the table unchanged."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from experiments.continuous_unreal.plot_relative_presentation import BASELINES, CURVES, REFERENCE, read_reversed_curves, render
from experiments.continuous_unreal.realpic_expansion_plan import DATASETS

TABLES = Path(__file__).resolve().parent / "realpic_expansion" / "data"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stored(dataset: str, head: str, method: str, labels: str) -> tuple[float, float, float]:
    with CURVES.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["dataset"], row["head"], row["method"], row["labels"], row["reference"]) == (dataset, head, method, labels, REFERENCE):
                return float(row["mean"]), float(row["ci95_low"]), float(row["ci95_high"])
    raise AssertionError(f"missing stored row {dataset} {head} {method} {labels}")


def test_reversed_curves_favor_vreal_and_keep_the_horizon():
    curves = read_reversed_curves(CURVES)
    assert len(curves) == len(DATASETS) * 2 * len(BASELINES)
    stored_mean, stored_low, stored_high = _stored("kmnist", "masked", "random", "500")
    series = curves[("kmnist", "masked", "random")]
    assert series["mean"][-1] == -stored_mean
    assert series["low"][-1] == -stored_high
    assert series["high"][-1] == -stored_low
    assert series["low"][-1] <= series["mean"][-1] <= series["high"][-1]
    assert series["mean"].size == 461
    assert stored_mean < 0
    assert series["mean"][-1] > 0


def test_relative_slides_leave_the_locked_tables_unchanged(tmp_path):
    before = {name: _sha(TABLES / name) for name in ("expansion_contrasts.csv", "window_descriptions.csv", "label_efficiency.csv")}
    source = _sha(CURVES)
    manifest = render(tmp_path / "primary")
    after = {name: _sha(TABLES / name) for name in before}
    assert after == before
    assert _sha(CURVES) == source
    assert manifest["sign"] == "VREAL ε = 0.10 minus baseline"
    assert manifest["methods"] == ["random", "ordinary_bootstrap"]
    assert manifest["labels"] == [40, 500]
    assert manifest["input_sha256"]["accuracy_minus_realpic.csv"] == source
    for dataset in DATASETS:
        for head in ("masked", "dense"):
            low, high = manifest["y_limits"][f"{dataset}:{head}"]
            assert low < 0 < high
        if dataset in manifest["separate_y_axes"]:
            assert manifest["y_limits"][f"{dataset}:masked"] != manifest["y_limits"][f"{dataset}:dense"]
        else:
            assert manifest["y_limits"][f"{dataset}:masked"] == manifest["y_limits"][f"{dataset}:dense"]
    for name in manifest["files"]:
        written = tmp_path / "primary" / name
        assert written.is_file()
        assert written.stat().st_size > 10_000
    assert (tmp_path / "primary" / "fig_relative_accuracy_masked.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "primary" / "fig_relative_accuracy_dense.png").stat().st_size > 10_000
