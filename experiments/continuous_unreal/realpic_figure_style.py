"""Shared appearance for the REALPIC figure package.

Manuscript pages and 16:9 slides use the same method colors, line styles, and
names. REALPIC at epsilon 0.10 is the thick solid orange line. Line style
separates rules whose trajectories lie on top of each other.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PRIMARY_METHOD = "quadratic_eps0.10"

DISPLAY = {
    "cifar10": "CIFAR-10",
    "stl10": "STL-10",
    "svhn": "SVHN",
    "fashion_mnist": "Fashion-MNIST",
    "imagenette": "Imagenette",
    "mnist": "MNIST",
    "kmnist": "KMNIST",
    "usps": "USPS",
    "imagewoof": "Imagewoof",
}

# Color is Okabe–Ito or a close distinguishable extension. Line style is the
# second channel, so near-duplicate trajectories stay separable.
STYLES = {
    "quadratic_eps0.10": ("#D55E00", "-", "REALPIC ε = 0.10"),
    "quadratic_eps0.05": ("#E69F00", "--", "Quadratic ε = 0.05"),
    "quadratic_eps0.20": ("#CC79A7", ":", "Quadratic ε = 0.20"),
    "quadratic_eps0.50": ("#7F7F7F", "-.", "Quadratic ε = 0.50"),
    "random": ("#000000", "-", "Random"),
    "ordinary_bootstrap": ("#0072B2", "-", "Ordinary bootstrap"),
    "anchored_bootstrap": ("#56B4E9", "--", "Anchored bootstrap"),
    "margin": ("#009E73", "-", "Margin"),
    "leverage": ("#332288", "--", "Leverage"),
    "gaussian_qbc": ("#44AA99", "--", "Gaussian QBC"),
    "gaussian_head_bald": ("#882255", "-", "Gaussian-head BALD"),
    "rashomon_bald": ("#CC6677", "--", "Rashomon-BALD"),
    "breal": ("#117733", ":", "Continuous BREAL"),
    "coreset": ("#88CCEE", "-.", "Core-set"),
}

PRIMARY_METHODS = (
    "quadratic_eps0.10",
    "margin",
    "random",
    "ordinary_bootstrap",
    "gaussian_qbc",
    "breal",
    "gaussian_head_bald",
    "rashomon_bald",
    "coreset",
)
CONVENTIONAL_METHODS = (
    "quadratic_eps0.10",
    "random",
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "margin",
    "leverage",
    "coreset",
)
COMMITTEE_METHODS = (
    "quadratic_eps0.10",
    "gaussian_qbc",
    "breal",
    "ordinary_bootstrap",
    "gaussian_head_bald",
    "rashomon_bald",
)
EPSILON_METHODS = (
    "quadratic_eps0.05",
    "quadratic_eps0.10",
    "quadratic_eps0.20",
    "quadratic_eps0.50",
)
HEAD_DIMENSION = {"masked": 160, "dense": 1600}


def apply_style(mode: str) -> dict:
    if mode == "presentation":
        fonts = {"size": 13, "title": 15, "label": 13, "tick": 11, "legend": 11}
        geometry = {"linewidth": 2.0, "reference": 3.4, "grid": (13.333, 7.5)}
    elif mode == "manuscript":
        fonts = {"size": 9, "title": 10, "label": 9, "tick": 8, "legend": 8}
        geometry = {"linewidth": 1.35, "reference": 2.5, "grid": (7.5, 6.9)}
    else:
        raise ValueError(mode)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": fonts["size"],
            "axes.titlesize": fonts["title"],
            "axes.labelsize": fonts["label"],
            "axes.linewidth": 0.6,
            "xtick.labelsize": fonts["tick"],
            "ytick.labelsize": fonts["tick"],
            "legend.fontsize": fonts["legend"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
        }
    )
    return {"mode": mode, **fonts, **geometry}


def save_figure(figure: plt.Figure, path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "presentation":
        figure.savefig(path.with_suffix(".pdf"))
        figure.savefig(path.with_suffix(".png"), dpi=300)
    else:
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
        figure.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def legend_below(figure: plt.Figure, handles, labels, mode: str, columns: int) -> None:
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.205 if mode == "presentation" else 0.0),
        ncol=min(columns, 5),
        frameon=False,
        fontsize=11 if mode == "presentation" else 8,
    )


def padded_limits(low: float, high: float, minimum_pad: float = 0.8) -> tuple[float, float]:
    span = max(float(high - low), 1.0)
    pad = max(0.12 * span, minimum_pad)
    return float(low - pad), float(high + pad)


def band_limits(bands: list[tuple[np.ndarray, np.ndarray]], minimum_pad: float = 0.8) -> tuple[float, float]:
    low = min(float(np.nanmin(item[0])) for item in bands)
    high = max(float(np.nanmax(item[1])) for item in bands)
    return padded_limits(low, high, minimum_pad)
