"""Three presentation figures for the locked 40–500 primary comparison.

The curves come from ``publication/data/accuracy_absolute.csv``. Each band is
the Student-t interval already stored there, taken across the ten
representation means. The heatmap comes from
``publication/data/aulc_difference_by_dataset.csv``. Stored cells are
competitor minus VREAL. This figure draws the opposite difference, VREAL
minus the baseline, which is the sign of the locked primary contrasts.

Nothing here refits a head, reruns acquisition, or recomputes a Holm
adjustment. The equal-weight mean of the nine dataset cells is checked
against the locked primary point estimate and the figure is not written if
that check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from experiments.continuous_unreal.realpic_expansion_plan import DATASETS
from experiments.continuous_unreal.realpic_figure_style import DISPLAY, apply_style, padded_limits

ROOT = Path(__file__).resolve().parent
PUBLICATION = ROOT / "realpic_expansion" / "publication"
CURVES = PUBLICATION / "data" / "accuracy_absolute.csv"
AREAS = PUBLICATION / "data" / "aulc_difference_by_dataset.csv"
LOCKED = ROOT / "realpic_expansion" / "data" / "expansion_contrasts.csv"
DEFAULT_OUTPUT = PUBLICATION / "presentation" / "primary"

METHOD = "quadratic_eps0.10"
BASELINES = ("random", "ordinary_bootstrap")
CURVE_METHODS = (METHOD, "random", "ordinary_bootstrap")
# Solid, dashed, and dash-dot. Color alone is not the only distinction.
CURVE_STYLE = {
    METHOD: ("#D55E00", "-", 3.4, "VREAL ε = 0.10"),
    "random": ("#000000", "--", 2.15, "Random"),
    "ordinary_bootstrap": ("#0072B2", "-.", 2.15, "Ordinary bootstrap"),
}
HEADS = ("masked", "dense")
LABELS = np.arange(40, 501)
# A shared axis is used when the tighter head still occupies this fraction of
# the combined range. Below that, one head would be drawn nearly flat.
MATCH_FRACTION = 0.45
INTERVAL = "Student-t across representation means; pointwise, not simultaneous over labels"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse_locked(path: Path) -> None:
    resolved = path.resolve()
    for locked in (ROOT / "realpic_expansion" / "data", ROOT / "realpic_expansion" / "images"):
        base = locked.resolve()
        if resolved == base or base in resolved.parents:
            raise SystemExit(f"refusing to write inside the locked expansion record: {path}")


def _read_curves(path: Path) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    buckets: dict[tuple[str, str, str], list[tuple[int, float, float, float]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in CURVE_METHODS:
                continue
            if row["interval"] != INTERVAL or row["replicates"] != "10":
                raise ValueError(f"unexpected interval record for {row['dataset']} {row['head']} {row['method']}")
            key = (row["dataset"], row["head"], row["method"])
            buckets.setdefault(key, []).append(
                (int(row["labels"]), 100.0 * float(row["mean"]), 100.0 * float(row["ci95_low"]), 100.0 * float(row["ci95_high"]))
            )
    curves = {}
    for dataset in DATASETS:
        for head in HEADS:
            for method in CURVE_METHODS:
                rows = buckets.get((dataset, head, method))
                if rows is None:
                    raise ValueError(f"missing curve for {dataset} {head} {method}")
                rows.sort()
                found = [item[0] for item in rows]
                if found != list(LABELS):
                    raise ValueError(f"{dataset} {head} {method} labels are {found[:2]}..{found[-1:]} ({len(found)}), not 40..500")
                mean = np.asarray([item[1] for item in rows], dtype=np.float64)
                low = np.asarray([item[2] for item in rows], dtype=np.float64)
                high = np.asarray([item[3] for item in rows], dtype=np.float64)
                if not np.isfinite(mean).all() or not np.isfinite(low).all() or not np.isfinite(high).all():
                    raise ValueError(f"non-finite band for {dataset} {head} {method}")
                if np.any(low > mean) or np.any(mean > high):
                    raise ValueError(f"band is not ordered for {dataset} {head} {method}")
                curves[(dataset, head, method)] = {"mean": mean, "low": low, "high": high}
    if len(curves) != len(DATASETS) * len(HEADS) * len(CURVE_METHODS):
        raise ValueError(f"expected 54 curves, found {len(curves)}")
    return curves


def _read_areas(path: Path) -> dict[tuple[str, str, str], float]:
    cells = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in BASELINES or row["window"] != "40-500":
                continue
            if row["sign"] != "competitor minus REALPIC":
                raise ValueError(f"unexpected area sign: {row['sign']}")
            key = (row["dataset"], row["head"], row["method"])
            if key in cells:
                raise ValueError(f"duplicate area cell {key}")
            # Stored value is baseline minus VREAL. Display VREAL minus baseline.
            cells[key] = -float(row["difference_pp"])
    expected = {(dataset, head, method) for dataset in DATASETS for head in HEADS for method in BASELINES}
    missing = expected - set(cells)
    if missing:
        raise ValueError(f"missing area cells: {sorted(missing)[:4]}")
    if not all(math.isfinite(value) for value in cells.values()):
        raise ValueError("a heatmap cell is not finite")
    return cells


def _locked_primary(path: Path) -> dict[tuple[str, str], float]:
    estimates = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["family"] != "primary" or row["method"] != METHOD:
                continue
            estimates[(row["head"], row["baseline"])] = 100.0 * float(row["mean"])
    expected = {(head, baseline) for head in HEADS for baseline in BASELINES}
    if set(estimates) != expected:
        raise ValueError(f"locked primary rows are {sorted(estimates)}, not the four confirmatory contrasts")
    return estimates


def _check_equal_weight(cells: dict[tuple[str, str, str], float], locked: dict[tuple[str, str], float]) -> dict[str, float]:
    """The nine dataset means are equal-weight. This is a display check, not a new test."""
    gaps = {}
    for head in HEADS:
        for baseline in BASELINES:
            values = [cells[(dataset, head, baseline)] for dataset in DATASETS]
            estimate = float(np.mean(values))
            gap = abs(estimate - locked[(head, baseline)])
            if gap > 1e-8:
                raise ValueError(
                    f"{head} versus {baseline}: equal-weight dataset mean {estimate} differs from the locked "
                    f"primary estimate {locked[(head, baseline)]} by {gap}"
                )
            gaps[f"{head}:{baseline}"] = gap
    return gaps


def _snap(low: float, high: float) -> tuple[float, float]:
    return math.floor(low), math.ceil(high)


def y_limits(curves: dict[tuple[str, str, str], dict[str, np.ndarray]]) -> tuple[dict[tuple[str, str], tuple[float, float]], list[str]]:
    limits = {}
    separate = []
    for dataset in DATASETS:
        extents = {}
        for head in HEADS:
            series = [curves[(dataset, head, method)] for method in CURVE_METHODS]
            extents[head] = (
                min(float(np.min(item["low"])) for item in series),
                max(float(np.max(item["high"])) for item in series),
            )
        combined = (min(extents["masked"][0], extents["dense"][0]), max(extents["masked"][1], extents["dense"][1]))
        spans = {head: extents[head][1] - extents[head][0] for head in HEADS}
        union = combined[1] - combined[0]
        fraction = min(spans.values()) / union if union > 0 else 1.0
        if fraction >= MATCH_FRACTION:
            shared = _snap(*padded_limits(*combined, 0.8))
            limits[(dataset, "masked")] = shared
            limits[(dataset, "dense")] = shared
        else:
            for head in HEADS:
                limits[(dataset, head)] = _snap(*padded_limits(*extents[head], 0.8))
            separate.append(dataset)
    return limits, separate


def _note(separate: list[str]) -> str:
    base = "Bands are pointwise 95% intervals across representation means."
    if not separate:
        return base + " Each dataset uses the same y-axis on both heads."
    names = " and ".join(DISPLAY[name] for name in separate)
    return base + f" Y-axes match the other head except {names}."


def draw_accuracy(curves, limits, separate, head: str, path: Path) -> None:
    apply_style("presentation")
    figure = plt.figure(figsize=(13.333, 7.5))
    grid = figure.add_gridspec(3, 3, left=0.07, right=0.98, top=0.84, bottom=0.22, hspace=0.62, wspace=0.34)
    axes = np.asarray(grid.subplots(sharex=True))
    for axis, dataset in zip(axes.ravel(), DATASETS):
        for method in CURVE_METHODS:
            series = curves[(dataset, head, method)]
            color, linestyle, width, name = CURVE_STYLE[method]
            axis.fill_between(LABELS, series["low"], series["high"], color=color, alpha=0.16, linewidth=0, zorder=2)
            axis.plot(LABELS, series["mean"], color=color, linestyle=linestyle, linewidth=width, label=name, zorder=3)
        axis.set_xlim(40, 500)
        axis.set_ylim(*limits[(dataset, head)])
        axis.set_title(DISPLAY[dataset])
        axis.set_xticks([100, 200, 300, 400, 500])
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled pool images")
    for axis in axes[:, 0]:
        axis.set_ylabel("Accuracy (%)")
    figure.suptitle(f"{head.capitalize()} head", fontsize=16, y=0.975)
    figure.text(0.5, 0.915, _note(separate), ha="center", va="center", fontsize=12)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.125), ncol=3, frameon=False, fontsize=13)
    _write(figure, path)


def draw_heatmap(cells, path: Path) -> None:
    apply_style("presentation")
    grids = []
    for head in HEADS:
        grid = np.asarray(
            [[cells[(dataset, head, method)] for method in BASELINES] for dataset in DATASETS],
            dtype=np.float64,
        )
        grids.append(grid)
    limit = max(float(np.max(np.abs(grid))) for grid in grids)
    limit = max(limit, 0.05)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    figure, axes = plt.subplots(1, 2, figsize=(13.333, 7.5), sharey=True)
    figure.subplots_adjust(left=0.14, right=0.90, top=0.84, bottom=0.16, wspace=0.12)
    image = None
    cmap = plt.get_cmap("RdYlGn")
    for axis, grid, head in zip(axes, grids, HEADS):
        image = axis.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Random", "Ordinary bootstrap"])
        axis.set_title(f"{head.capitalize()} head")
        for row in range(grid.shape[0]):
            for column in range(grid.shape[1]):
                value = float(grid[row, column])
                red, green, blue, _alpha = cmap(norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                axis.text(
                    column,
                    row,
                    f"{value:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if luminance < 0.45 else "#111111",
                )
    axes[0].set_yticks(np.arange(len(DATASETS)))
    axes[0].set_yticklabels([DISPLAY[name] for name in DATASETS])
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.03).set_label("VREAL ε = 0.10 minus baseline (percentage points)")
    figure.suptitle("Normalized 40–500 accuracy area", fontsize=16)
    figure.text(
        0.5,
        0.045,
        "Green: VREAL ε = 0.10 has the larger area. Red: the baseline has the larger area.",
        ha="center",
        va="center",
        fontsize=13,
    )
    _write(figure, path)


def _write(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(figure)


def render(output: Path) -> dict:
    _refuse_locked(output)
    curves = _read_curves(CURVES)
    cells = _read_areas(AREAS)
    gaps = _check_equal_weight(cells, _locked_primary(LOCKED))
    limits, separate = y_limits(curves)
    draw_accuracy(curves, limits, separate, "masked", output / "fig_accuracy_masked")
    draw_accuracy(curves, limits, separate, "dense", output / "fig_accuracy_dense")
    draw_heatmap(cells, output / "fig_aulc_baselines")
    manifest = {
        "source": "locked 40–500 expansion display tables",
        "methods": list(CURVE_METHODS),
        "method_label": CURVE_STYLE[METHOD][3],
        "method_id": METHOD,
        "interval": INTERVAL,
        "heatmap_sign": "VREAL ε = 0.10 minus baseline",
        "heatmap_unit": "percentage points of normalized 40–500 accuracy area",
        "match_fraction": MATCH_FRACTION,
        "separate_y_axes": separate,
        "y_limits": {f"{dataset}:{head}": list(limits[(dataset, head)]) for dataset in DATASETS for head in HEADS},
        "equal_weight_gap": gaps,
        "input_sha256": {"accuracy_absolute.csv": _sha256(CURVES), "aulc_difference_by_dataset.csv": _sha256(AREAS), "expansion_contrasts.csv": _sha256(LOCKED)},
        "files": [
            "fig_accuracy_masked.pdf",
            "fig_accuracy_masked.png",
            "fig_accuracy_dense.pdf",
            "fig_accuracy_dense.png",
            "fig_aulc_baselines.pdf",
            "fig_aulc_baselines.png",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the three primary presentation figures from the locked display tables.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = render(args.output)
    print(f"PRIMARY_PRESENTATION_FIGURES {len(manifest['files'])} files -> {args.output}")


if __name__ == "__main__":
    main()
