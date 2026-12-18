"""Two relative-accuracy slides from the stored paired differences.

``publication/data/accuracy_minus_realpic.csv`` stores competitor minus
REALPIC, in percentage points, for labels 40 through 500. These figures
draw the opposite difference, so a positive value favors VREAL at
epsilon 0.10. Reversing the difference also swaps the stored interval
endpoints. Only random and ordinary bootstrap are drawn.

Nothing here refits a head or reruns acquisition.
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

from experiments.continuous_unreal.realpic_expansion_plan import DATASETS
from experiments.continuous_unreal.realpic_figure_style import DISPLAY, apply_style, padded_limits

ROOT = Path(__file__).resolve().parent
PUBLICATION = ROOT / "realpic_expansion" / "publication"
CURVES = PUBLICATION / "data" / "accuracy_minus_realpic.csv"
DEFAULT_OUTPUT = PUBLICATION / "presentation" / "primary"

REFERENCE = "quadratic_eps0.10"
BASELINES = ("random", "ordinary_bootstrap")
# Dashed black and dash-dot blue. Both lines stay thin; style carries the distinction.
CURVE_STYLE = {
    "random": ("#000000", "--", 1.6, "Random"),
    "ordinary_bootstrap": ("#0072B2", "-.", 1.6, "Ordinary bootstrap QBC"),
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


def _snap(low: float, high: float) -> tuple[float, float]:
    return math.floor(low), math.ceil(high)


def read_reversed_curves(path: Path) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    """Return VREAL minus baseline. Stored intervals are reversed with the sign."""
    buckets: dict[tuple[str, str, str], list[tuple[int, float, float, float]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in BASELINES or row["reference"] != REFERENCE:
                continue
            if row["interval"] != INTERVAL or row["replicates"] != "10":
                raise ValueError(f"unexpected interval record for {row['dataset']} {row['head']} {row['method']}")
            stored_mean = float(row["mean"])
            stored_low = float(row["ci95_low"])
            stored_high = float(row["ci95_high"])
            if stored_low > stored_mean or stored_mean > stored_high:
                raise ValueError(f"stored band is not ordered for {row['dataset']} {row['head']} {row['method']} at {row['labels']}")
            key = (row["dataset"], row["head"], row["method"])
            buckets.setdefault(key, []).append((int(row["labels"]), -stored_mean, -stored_high, -stored_low))
    curves = {}
    for dataset in DATASETS:
        for head in HEADS:
            for method in BASELINES:
                rows = buckets.get((dataset, head, method))
                if rows is None:
                    raise ValueError(f"missing curve for {dataset} {head} {method}")
                rows.sort()
                found = [item[0] for item in rows]
                if found != list(LABELS):
                    raise ValueError(f"{dataset} {head} {method} labels are {found[0]}..{found[-1]} ({len(found)}), not 40..500")
                mean = np.asarray([item[1] for item in rows], dtype=np.float64)
                low = np.asarray([item[2] for item in rows], dtype=np.float64)
                high = np.asarray([item[3] for item in rows], dtype=np.float64)
                if not np.isfinite(mean).all() or not np.isfinite(low).all() or not np.isfinite(high).all():
                    raise ValueError(f"non-finite band for {dataset} {head} {method}")
                if np.any(low > mean) or np.any(mean > high):
                    raise ValueError(f"reversed band is not ordered for {dataset} {head} {method}")
                curves[(dataset, head, method)] = {"mean": mean, "low": low, "high": high}
    if len(curves) != len(DATASETS) * len(HEADS) * len(BASELINES):
        raise ValueError(f"expected 36 curves, found {len(curves)}")
    return curves


def y_limits(curves: dict[tuple[str, str, str], dict[str, np.ndarray]]) -> tuple[dict[tuple[str, str], tuple[float, float]], list[str]]:
    limits = {}
    separate = []
    for dataset in DATASETS:
        extents = {}
        for head in HEADS:
            series = [curves[(dataset, head, method)] for method in BASELINES]
            low = min(float(np.min(item["low"])) for item in series)
            high = max(float(np.max(item["high"])) for item in series)
            extents[head] = (min(low, 0.0), max(high, 0.0))
        combined = (min(extents["masked"][0], extents["dense"][0]), max(extents["masked"][1], extents["dense"][1]))
        spans = {head: extents[head][1] - extents[head][0] for head in HEADS}
        union = combined[1] - combined[0]
        fraction = min(spans.values()) / union if union > 0 else 1.0
        if fraction >= MATCH_FRACTION:
            shared = _snap(*padded_limits(*combined, 0.4))
            limits[(dataset, "masked")] = shared
            limits[(dataset, "dense")] = shared
        else:
            for head in HEADS:
                limits[(dataset, head)] = _snap(*padded_limits(*extents[head], 0.4))
            separate.append(dataset)
    return limits, separate


def _note(separate: list[str]) -> str:
    first = "Positive values favor VREAL ε = 0.10. Bands are paired pointwise 95% intervals across representation means."
    if not separate:
        second = "Each dataset uses the same y-axis on both heads."
    elif len(separate) == 1:
        second = f"Y-axes match across heads except {DISPLAY[separate[0]]}."
    else:
        names = ", ".join(DISPLAY[name] for name in separate[:-1]) + f", and {DISPLAY[separate[-1]]}"
        second = f"Y-axes match across heads except {names}."
    return first + "\n" + second


def draw_relative(curves, limits, separate, head: str, path: Path) -> None:
    apply_style("presentation")
    figure = plt.figure(figsize=(13.333, 7.5))
    grid = figure.add_gridspec(3, 3, left=0.07, right=0.98, top=0.78, bottom=0.20, hspace=0.62, wspace=0.34)
    axes = np.asarray(grid.subplots(sharex=True))
    for axis, dataset in zip(axes.ravel(), DATASETS):
        axis.axhline(0.0, color="#4d4d4d", linewidth=0.8, zorder=1)
        for method in BASELINES:
            series = curves[(dataset, head, method)]
            color, linestyle, width, name = CURVE_STYLE[method]
            axis.fill_between(LABELS, series["low"], series["high"], color=color, alpha=0.18, linewidth=0, zorder=2)
            axis.plot(LABELS, series["mean"], color=color, linestyle=linestyle, linewidth=width, label=name, zorder=3)
        axis.set_xlim(40, 500)
        axis.set_ylim(*limits[(dataset, head)])
        axis.set_title(DISPLAY[dataset])
        axis.set_xticks([100, 200, 300, 400, 500])
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled pool images")
    for axis in axes[:, 0]:
        axis.set_ylabel("VREAL − baseline (pp)")
    figure.suptitle(f"{head.capitalize()} head", fontsize=16, y=0.975)
    figure.text(0.5, 0.90, _note(separate), ha="center", va="center", fontsize=11, linespacing=1.35)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.105), ncol=2, frameon=False, fontsize=13)
    _write(figure, path)


def _write(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(figure)


def render(output: Path) -> dict:
    _refuse_locked(output)
    curves = read_reversed_curves(CURVES)
    limits, separate = y_limits(curves)
    draw_relative(curves, limits, separate, "masked", output / "fig_relative_accuracy_masked")
    draw_relative(curves, limits, separate, "dense", output / "fig_relative_accuracy_dense")
    manifest = {
        "source": "accuracy_minus_realpic.csv",
        "sign": "VREAL ε = 0.10 minus baseline",
        "stored_sign": "baseline minus REALPIC",
        "methods": list(BASELINES),
        "reference": REFERENCE,
        "labels": [40, 500],
        "unit": "percentage points",
        "interval": INTERVAL,
        "match_fraction": MATCH_FRACTION,
        "separate_y_axes": separate,
        "y_limits": {f"{dataset}:{head}": list(limits[(dataset, head)]) for dataset in DATASETS for head in HEADS},
        "input_sha256": {"accuracy_minus_realpic.csv": _sha256(CURVES)},
        "files": [
            "fig_relative_accuracy_masked.pdf",
            "fig_relative_accuracy_masked.png",
            "fig_relative_accuracy_dense.pdf",
            "fig_relative_accuracy_dense.png",
        ],
    }
    (output / "relative_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the two relative-accuracy presentation figures from the stored difference table.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = render(args.output)
    print(f"RELATIVE_PRESENTATION_FIGURES {len(manifest['files'])} files -> {args.output}")


if __name__ == "__main__":
    main()
