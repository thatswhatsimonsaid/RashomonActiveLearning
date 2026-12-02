"""Draw the consolidated report figures from the saved Stage 6 summary.

This script does not fit a model and does not draw a new sample. It reads
experiments/study3_regression/stage6/output/stage6_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "experiments/study3_regression/stage6/output/stage6_summary.json"
OUT = Path(__file__).resolve().parent

EPSILONS = (0.05, 0.2, 0.5, 1.0)
BETAS = (0.0, 1.0, 10.0, 50.0)
DGPS = ("piecewise", "irrelevant", "gaussian_noise", "misspecified")
DGP_TITLE = {
    "piecewise": "Piecewise constant",
    "irrelevant": "Irrelevant features",
    "gaussian_noise": "Gaussian noise",
    "misspecified": "Tree plus linear",
}


def method_name(epsilon, beta) -> str:
    if beta == 0.0:
        return f"unreal_e{epsilon:g}"
    return f"breal_e{epsilon:g}_b{beta:g}"


def load():
    return json.loads(SUMMARY.read_text())


def curve(summary, dgp, name):
    points = summary["dgps"][dgp]["methods"][name]["primary"]["pointwise"]
    return np.array([point["mean"] for point in points], dtype=float)


def cell(summary, dgp, epsilon, beta, field):
    name = method_name(epsilon, beta)
    return summary["dgps"][dgp]["methods"][name]["primary"][field]["mean"]


def paired(summary, dgp, epsilon, beta, field):
    name = method_name(epsilon, beta)
    block = summary["dgps"][dgp]["comparisons"][name]["bootstrap_rand"][field]
    return block["mean"]


def matrix(summary, dgp, reader):
    values = np.zeros((len(EPSILONS), len(BETAS)))
    for i, epsilon in enumerate(EPSILONS):
        for j, beta in enumerate(BETAS):
            values[i, j] = reader(summary, dgp, epsilon, beta)
    return values


def learning_curves(summary):
    labels = np.arange(20, 41)
    baselines = [
        ("passive", "Passive", "#4c4c4c", "-"),
        ("igs", "iGS", "#7a4e9b", "-"),
        ("rf_qbc", "RF-QBC", "#e07a00", "-"),
        ("bootstrap_det", "Bootstrap, deterministic", "#2a9d4a", "-"),
        ("bootstrap_rand", "Bootstrap, randomized", "#c0392b", "-"),
    ]
    unreal = [
        (0.05, "#9ecae1"),
        (0.2, "#4292c6"),
        (0.5, "#2171b5"),
        (1.0, "#08306b"),
    ]
    breal = [
        (1.0, "#fdd0a2"),
        (10.0, "#fd8d3c"),
        (50.0, "#d94801"),
    ]
    figure, axes = plt.subplots(2, 4, figsize=(14.5, 7.2), sharex=True)
    for column, dgp in enumerate(DGPS):
        top = axes[0, column]
        bottom = axes[1, column]
        for name, label, color, style in baselines:
            series = curve(summary, dgp, name)
            top.plot(labels, series, color=color, linestyle=style, linewidth=1.3, label=label)
            bottom.plot(labels, series, color=color, linestyle=style, linewidth=1.3, label=label)
        for epsilon, color in unreal:
            top.plot(
                labels,
                curve(summary, dgp, method_name(epsilon, 0.0)),
                color=color,
                linewidth=1.6,
                label=f"UNREAL ε={epsilon:g}",
            )
        for beta, color in breal:
            bottom.plot(
                labels,
                curve(summary, dgp, method_name(1.0, beta)),
                color=color,
                linewidth=1.6,
                label=f"BREAL ε=1, β={beta:g}",
            )
        bottom.plot(
            labels,
            curve(summary, dgp, method_name(1.0, 0.0)),
            color="#08306b",
            linewidth=1.4,
            linestyle="--",
            label="UNREAL ε=1",
        )
        top.set_title(DGP_TITLE[dgp])
        bottom.set_xlabel("Labeled sample size")
        top.grid(True, alpha=0.3)
        bottom.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Excess risk")
    axes[1, 0].set_ylabel("Excess risk")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    handles, legend_labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    figure.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(figure)


def _heatmaps(summary, reader, path, title, diverging, fmt):
    figure, axes = plt.subplots(1, 4, figsize=(14.2, 3.6))
    matrices = [matrix(summary, dgp, reader) for dgp in DGPS]
    if diverging:
        limit = max(abs(values).max() for values in matrices)
        limit = max(limit, 1e-6)
        vmin, vmax = -limit, limit
        cmap = "RdBu_r"
    else:
        vmin = min(values.min() for values in matrices)
        vmax = max(values.max() for values in matrices)
        cmap = "viridis_r"
    image = None
    for axis, dgp, values in zip(axes, DGPS, matrices):
        image = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        axis.set_xticks(range(len(BETAS)), [f"{beta:g}" for beta in BETAS])
        axis.set_yticks(range(len(EPSILONS)), [f"{epsilon:g}" for epsilon in EPSILONS])
        axis.set_xlabel("β")
        axis.set_title(DGP_TITLE[dgp])
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                shade = (values[i, j] - vmin) / (vmax - vmin + 1e-12)
                color = "white" if shade < 0.25 or shade > 0.75 else "black"
                if diverging:
                    color = "black" if abs(values[i, j]) < 0.45 * (vmax - vmin) else "white"
                axis.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=7, color=color)
    axes[0].set_ylabel("ε")
    figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    figure.suptitle(title, y=1.05)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def diagnostics(summary):
    queries = 30 * 20
    readers = [
        (
            "Mean committee size",
            lambda s, dgp, epsilon, beta: s["dgps"][dgp]["methods"][method_name(epsilon, beta)]["diagnostics"][
                "mean_committee_size"
            ],
            "{:.1f}",
        ),
        (
            "Mean effective size",
            lambda s, dgp, epsilon, beta: s["dgps"][dgp]["methods"][method_name(epsilon, beta)]["diagnostics"][
                "mean_effective_size"
            ],
            "{:.1f}",
        ),
        (
            "Zero-disagreement frequency",
            lambda s, dgp, epsilon, beta: s["dgps"][dgp]["methods"][method_name(epsilon, beta)]["diagnostics"][
                "degenerate_queries"
            ]
            / queries,
            "{:.2f}",
        ),
        (
            "Solver seconds per replication",
            lambda s, dgp, epsilon, beta: s["dgps"][dgp]["methods"][method_name(epsilon, beta)]["diagnostics"][
                "mean_seconds_per_rep"
            ],
            "{:.2f}",
        ),
    ]
    figure, axes = plt.subplots(4, 4, figsize=(13.5, 11.0))
    for row, (title, reader, fmt) in enumerate(readers):
        matrices = [matrix(summary, dgp, reader) for dgp in DGPS]
        vmin = min(values.min() for values in matrices)
        vmax = max(values.max() for values in matrices)
        image = None
        for column, (dgp, values) in enumerate(zip(DGPS, matrices)):
            axis = axes[row, column]
            image = axis.imshow(values, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
            axis.set_xticks(range(len(BETAS)), [f"{beta:g}" for beta in BETAS])
            axis.set_yticks(range(len(EPSILONS)), [f"{epsilon:g}" for epsilon in EPSILONS])
            if row == 0:
                axis.set_title(DGP_TITLE[dgp])
            if row == 3:
                axis.set_xlabel("β")
            if column == 0:
                axis.set_ylabel(title + "\nε")
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    shade = (values[i, j] - vmin) / (vmax - vmin + 1e-12)
                    color = "white" if shade > 0.65 else "black"
                    axis.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=7, color=color)
        figure.colorbar(image, ax=axes[row, :], fraction=0.02, pad=0.02)
    figure.savefig(OUT / "diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    summary = load()["summary"]
    learning_curves(summary)
    _heatmaps(
        summary,
        lambda s, dgp, epsilon, beta: cell(s, dgp, epsilon, beta, "terminal"),
        OUT / "heatmap_terminal_risk.png",
        "Terminal excess risk. Lower is better. β = 0 is UNREAL.",
        diverging=False,
        fmt="{:.3f}",
    )
    _heatmaps(
        summary,
        lambda s, dgp, epsilon, beta: cell(s, dgp, epsilon, beta, "integrated"),
        OUT / "heatmap_integrated_risk.png",
        "Integrated excess risk. Lower is better. β = 0 is UNREAL.",
        diverging=False,
        fmt="{:.3f}",
    )
    _heatmaps(
        summary,
        lambda s, dgp, epsilon, beta: paired(s, dgp, epsilon, beta, "terminal"),
        OUT / "heatmap_terminal_vs_randomized.png",
        "Terminal excess risk minus randomized bootstrap. Blue favors the Rashomon rule.",
        diverging=True,
        fmt="{:+.3f}",
    )
    _heatmaps(
        summary,
        lambda s, dgp, epsilon, beta: paired(s, dgp, epsilon, beta, "integrated"),
        OUT / "heatmap_integrated_vs_randomized.png",
        "Integrated excess risk minus randomized bootstrap. Blue favors the Rashomon rule.",
        diverging=True,
        fmt="{:+.3f}",
    )
    diagnostics(summary)


if __name__ == "__main__":
    main()
