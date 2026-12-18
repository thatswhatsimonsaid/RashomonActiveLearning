"""The three primary slides read stored curves and areas. They do not rewrite the locked tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.continuous_unreal.plot_primary_presentation import (
    BASELINES,
    CURVES,
    LOCKED,
    METHOD,
    render,
)
from experiments.continuous_unreal.realpic_expansion_plan import DATASETS

TABLES = Path(__file__).resolve().parent / "realpic_expansion" / "data"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_primary_slides_use_stored_values_and_leave_the_lock_unchanged(tmp_path):
    before = {name: _sha(TABLES / name) for name in ("expansion_contrasts.csv", "window_descriptions.csv", "label_efficiency.csv")}
    manifest = render(tmp_path / "primary")
    after = {name: _sha(TABLES / name) for name in before}
    assert after == before
    assert manifest["method_id"] == METHOD
    assert manifest["methods"] == [METHOD, "random", "ordinary_bootstrap"]
    assert manifest["heatmap_sign"] == "VREAL ε = 0.10 minus baseline"
    assert manifest["separate_y_axes"] == ["mnist", "kmnist"]
    for dataset in DATASETS:
        if dataset in manifest["separate_y_axes"]:
            assert manifest["y_limits"][f"{dataset}:masked"] != manifest["y_limits"][f"{dataset}:dense"]
        else:
            assert manifest["y_limits"][f"{dataset}:masked"] == manifest["y_limits"][f"{dataset}:dense"]
    assert max(manifest["equal_weight_gap"].values()) <= 1e-8
    for name in manifest["files"]:
        written = tmp_path / "primary" / name
        assert written.is_file()
        assert written.stat().st_size > 10_000
    assert (tmp_path / "primary" / "fig_accuracy_masked.pdf").read_bytes().startswith(b"%PDF")
    stored = json.loads((tmp_path / "primary" / "manifest.json").read_text())
    assert stored["input_sha256"]["accuracy_absolute.csv"] == _sha(CURVES)
    assert stored["input_sha256"]["expansion_contrasts.csv"] == _sha(LOCKED)
    assert set(stored["equal_weight_gap"]) == {f"{head}:{baseline}" for head in ("masked", "dense") for baseline in BASELINES}
