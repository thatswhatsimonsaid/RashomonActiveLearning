"""Design figures and tables for the REALPIC expansion.

The numbers in this file are the locked variance components and the planning
standard errors computed from them. They are not estimates from an expanded
trajectory. A probe JSON, when present, adds the measured step times.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent / "realpic_expansion"
IMAGES = ROOT / "images"
TABLES = ROOT / "tables"
DATA = ROOT / "data"

COMPONENTS = {
    "masked_random": {
        "cifar10": (0.0001551610215356449, 0.0),
        "stl10": (0.0005397496956291195, 8.79179419733766e-06),
        "svhn": (6.232640329064258e-05, 3.067406036681843e-06),
        "fashion_mnist": (0.00015996962595459077, 0.0001577779655616865),
        "imagenette": (0.00016459410674304713, 8.67328926661575e-05),
        "mnist": (7.77783875732422e-06, 1.0136381469724997e-06),
        "kmnist": (0.00018062377524170005, 0.0),
        "usps": (2.0237468291973487e-05, 3.0095422314491512e-05),
        "imagewoof": (0.00029205790995955267, 0.0),
    },
    "dense_random": {
        "cifar10": (2.8303762990722845e-05, 5.3680834471026215e-06),
        "stl10": (0.0005416233557968141, 0.0),
        "svhn": (3.913642784404539e-05, 1.0784797368406828e-05),
        "fashion_mnist": (3.0232355129394856e-05, 7.099786548013946e-06),
        "imagenette": (0.00020965233072335642, 0.0),
        "mnist": (1.4108897827148515e-06, 9.915386645507353e-07),
        "kmnist": (2.131052589843773e-05, 3.6500502096355493e-06),
        "usps": (8.605201147006826e-06, 9.974031278851395e-07),
        "imagewoof": (0.000434017921914068, 0.0),
    },
    "masked_bootstrap": {
        "cifar10": (3.9390278413085826e-05, 3.1630462565092024e-07),
        "stl10": (0.0003918795077743518, 4.633713958435151e-05),
        "svhn": (3.139343081347277e-05, 5.578078937978901e-06),
        "fashion_mnist": (1.882308460693329e-05, 0.0),
        "imagenette": (5.6148260214030125e-05, 0.0),
        "mnist": (1.1059657470705078e-07, 8.139045011393043e-07),
        "kmnist": (3.904273107910216e-06, 0.0),
        "usps": (6.602453774573613e-07, 2.9447219550140553e-06),
        "imagewoof": (0.00020230195768958405, 0.0),
    },
    "dense_bootstrap": {
        "cifar10": (3.900842160400421e-05, 4.823327003092399e-06),
        "stl10": (0.00028963024500274637, 3.114328304036698e-06),
        "svhn": (1.0902944008561337e-05, 5.127756129527694e-06),
        "fashion_mnist": (1.1844685666503542e-05, 5.353515607259353e-06),
        "imagenette": (7.059818699858557e-05, 3.4614506515222175e-06),
        "mnist": (7.137945629882925e-07, 3.4598388427736357e-07),
        "kmnist": (6.161138547363212e-06, 3.0276361816389266e-08),
        "usps": (3.4987342502651992e-06, 8.749086999517783e-07),
        "imagewoof": (0.0002678286466187479, 0.0),
    },
}
CONTRAST_LABEL = {
    "masked_random": "Masked vs random",
    "dense_random": "Dense vs random",
    "masked_bootstrap": "Masked vs bootstrap",
    "dense_bootstrap": "Dense vs bootstrap",
}
CONTRAST_COLOR = {
    "masked_random": "#D55E00",
    "dense_random": "#E69F00",
    "masked_bootstrap": "#0072B2",
    "dense_bootstrap": "#009E73",
}
DESIGNS = ((4, 5), (10, 5), (10, 10), (4, 25), (10, 25))
DATASETS = (
    "cifar10",
    "stl10",
    "svhn",
    "fashion_mnist",
    "imagenette",
    "mnist",
    "kmnist",
    "usps",
    "imagewoof",
)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(figure: plt.Figure, stem: str) -> None:
    figure.savefig(IMAGES / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(IMAGES / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def model_se(components: dict[str, tuple[float, float]], replicates: int, seeds: int) -> float:
    """Equal-weight standard error, in percentage points, of a nine-dataset mean."""
    variances = [(sigma2_rep + sigma2_seed / seeds) / replicates for sigma2_seed, sigma2_rep in components.values()]
    variance_of_mean = sum(variances) / (len(variances) ** 2)
    return 100.0 * math.sqrt(variance_of_mean)


def write_variance_csv() -> None:
    path = DATA / "variance_components.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "contrast",
                "dataset",
                "sigma2_seed",
                "sigma2_rep",
                "sd_seed_pp",
                "sd_rep_pp",
                "seed_share_at_5",
                "seed_share_at_10",
            ],
        )
        writer.writeheader()
        for contrast, components in COMPONENTS.items():
            for dataset in DATASETS:
                sigma2_seed, sigma2_rep = components[dataset]
                share5 = (sigma2_seed / 5.0) / (sigma2_rep + sigma2_seed / 5.0)
                share10 = (sigma2_seed / 10.0) / (sigma2_rep + sigma2_seed / 10.0)
                writer.writerow(
                    {
                        "contrast": contrast,
                        "dataset": dataset,
                        "sigma2_seed": f"{sigma2_seed:.12e}",
                        "sigma2_rep": f"{sigma2_rep:.12e}",
                        "sd_seed_pp": f"{100 * math.sqrt(sigma2_seed):.6f}",
                        "sd_rep_pp": f"{100 * math.sqrt(sigma2_rep):.6f}",
                        "seed_share_at_5": f"{share5:.6f}",
                        "seed_share_at_10": f"{share10:.6f}",
                    }
                )


def write_se_csv() -> list[dict]:
    rows = []
    for replicates, seeds in DESIGNS:
        for contrast, components in COMPONENTS.items():
            rows.append(
                {
                    "replicates": replicates,
                    "seeds": seeds,
                    "design": f"{replicates}x{seeds}",
                    "contrast": contrast,
                    "model_se_pp": f"{model_se(components, replicates, seeds):.6f}",
                    "chosen": int(replicates == 10 and seeds == 10),
                }
            )
    path = DATA / "sample_size_se.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def figure_sample_size(rows: list[dict]) -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(4.6, 2.8))
    labels = [f"{replicates}×{seeds}" for replicates, seeds in DESIGNS]
    for contrast in COMPONENTS:
        series = [float(row["model_se_pp"]) for row in rows if row["contrast"] == contrast]
        axis.plot(
            range(len(DESIGNS)),
            series,
            marker="o",
            markersize=3.5,
            linewidth=1.0,
            color=CONTRAST_COLOR[contrast],
            label=CONTRAST_LABEL[contrast],
        )
    axis.axvspan(1.5, 2.5, color="#D55E00", alpha=0.08, linewidth=0)
    axis.set_xticks(range(len(DESIGNS)))
    axis.set_xticklabels(labels)
    axis.set_ylabel("Model SE (percentage points)")
    axis.set_xlabel("Representations × seeds")
    axis.legend(frameon=False, fontsize=6, loc="upper right")
    figure.tight_layout()
    save(figure, "fig_sample_size")


def _squared_radii(dimension: int, count: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    uniform = 2.0 * rng.random(count) ** (2.0 / dimension)
    gaussian = (2.0 / (dimension + 2.0)) * chi2.rvs(dimension, size=count, random_state=rng)
    alpha = float(dimension - 1)
    upper = 2.0 * alpha
    cdf_upper = float(chi2.cdf(upper, dimension))
    breal = chi2.ppf(rng.random(count) * cdf_upper, dimension) / alpha
    # α = 1 puts a slowly varying factor on the same shell as the uniform law.
    # The chi-square CDF at 2 underflows, so this curve is drawn by rejection.
    order_one = []
    while len(order_one) < count:
        candidate = 2.0 * rng.random(count) ** (2.0 / dimension)
        accept = rng.random(count) < np.exp(-0.5 * candidate)
        order_one.extend(candidate[accept].tolist())
    return {
        "Uniform": uniform,
        "Gaussian match": gaussian,
        "BREAL": breal,
        "Gibbs α = 1": np.asarray(order_one[:count]),
    }


def figure_radius_laws() -> None:
    apply_style()
    rng = np.random.default_rng(0)
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=False)
    colors = {
        "Uniform": "#D55E00",
        "Gaussian match": "#0072B2",
        "BREAL": "#009E73",
        "Gibbs α = 1": "#332288",
    }
    for axis, dimension in zip(axes, (160, 1600)):
        draws = _squared_radii(dimension, 200_000, rng)
        bins = np.linspace(0.0, 2.4, 121)
        for name, values in draws.items():
            axis.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.1,
                color=colors[name],
                label=name,
            )
        axis.axvline(2.0, color="#000000", linewidth=0.6, linestyle="--")
        axis.set_xlim(0.0, 2.4)
        axis.set_xlabel(r"Whitened squared radius $\|z\|^2$")
        axis.set_title(f"d = {dimension}")
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=6, loc="upper left")
    figure.tight_layout()
    save(figure, "fig_radius_laws")


def write_design_tex() -> None:
    text = r"""\begin{tabular}{ll}
\toprule
Factor & Locked value \\
\midrule
Datasets & 9 existing datasets \\
Representations per dataset & 10, replicates 0--9 \\
Active-learning seeds per representation & 10, seeds 0--9 \\
Heads & masked and dense \\
Label path & 40 to 500 \\
Original acquisition rules & all nine \\
Added rules & Gaussian QBC, Gaussian-head BALD, Rashomon-BALD, BREAL, core-set \\
Primary tolerance & $\varepsilon = 0.10$ \\
BREAL radial mode & $\|z\|^2 = 1$, so $\alpha = d - 1$ \\
BALD temperature & 1, softmax of quadratic scores \\
Committee sizes & 1{,}024 masked, 8{,}192 dense \\
Confirmatory window & accuracy AULC, 40--500 \\
Locked window, not replaced & accuracy AULC, 40--200, on the original $4\times 5$ grid \\
\bottomrule
\end{tabular}
"""
    (TABLES / "design.tex").write_text(text)


def write_se_tex(rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Design & Masked vs random & Dense vs random & Masked vs bootstrap & Dense vs bootstrap \\",
        r"\midrule",
    ]
    for replicates, seeds in DESIGNS:
        cells = []
        for contrast in COMPONENTS:
            value = next(
                float(row["model_se_pp"])
                for row in rows
                if row["replicates"] == replicates and row["seeds"] == seeds and row["contrast"] == contrast
            )
            cells.append(f"{value:.3f}")
        mark = r"\textbf{" + f"{replicates}$\\times${seeds}" + "}" if (replicates, seeds) == (10, 10) else f"{replicates}$\\times${seeds}"
        lines.append(mark + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / "sample_size_se.tex").write_text("\n".join(lines))


def integrate_step(times: dict[int, float]) -> float:
    """Seconds for queries at 40..499 labels, interpolating the three probe budgets."""
    t40, t200, t500 = times[40], times[200], times[500]
    return 160.0 * (t40 + t200) / 2.0 + 300.0 * (t200 + t500) / 2.0


def extension_step(times: dict[int, float]) -> float:
    """Seconds for queries at 200..499 labels."""
    return 300.0 * (times[200] + times[500]) / 2.0


# Planning hours. New-method totals are historical quadratic hours times the
# fresh-run shape factor times the ratio of probe integrals (job 6161659).
# Absolute probe seconds are not used, because an earlier quadratic probe ran
# slower than the historical mean. Core-set is the incremental update.
WORKLOAD_HOURS = (
    ("Dense quadratic, four radii", 569.6, "#D55E00"),
    ("Dense Gaussian-head BALD", 290.8, "#882255"),
    ("Dense Rashomon-BALD", 284.8, "#AA4499"),
    ("All masked committee rules", 237.2, "#CC79A7"),
    ("Dense bootstrap, both rules", 148.9, "#0072B2"),
    ("Dense continuous BREAL", 147.9, "#009E73"),
    ("Dense Gaussian QBC", 140.3, "#56B4E9"),
    ("Core-set and pointwise rules", 5.8, "#000000"),
)


def figure_workload() -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(5.2, 2.8))
    labels = [row[0] for row in WORKLOAD_HOURS][::-1]
    values = [row[1] for row in WORKLOAD_HOURS][::-1]
    colors = [row[2] for row in WORKLOAD_HOURS][::-1]
    axis.barh(range(len(values)), values, color=colors, height=0.7)
    axis.set_yticks(range(len(values)))
    axis.set_yticklabels(labels)
    axis.set_xlabel("Trajectory compute (hours)")
    figure.tight_layout()
    save(figure, "fig_workload")
    with (DATA / "workload.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["component", "hours"])
        writer.writeheader()
        for name, hours, _color in WORKLOAD_HOURS:
            writer.writerow({"component": name, "hours": f"{hours:.1f}"})
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Component & Hours \\",
        r"\midrule",
    ]
    for name, hours, _color in WORKLOAD_HOURS:
        lines.append(name.replace("&", r"\&") + f" & {hours:.1f} " + r"\\")
    lines.extend(
        [
            r"\midrule",
            r"Total trajectory compute & 1{,}825 \\",
            r"Process startup, 900 seed-jobs & 18 \\",
            r"Allocation hours & 1{,}843 \\",
            r"Core-hours at 4 cores & 7{,}370 \\",
            r"GPU-hours, 54 new representations & 17.7 \\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    (TABLES / "workload.tex").write_text("\n".join(lines))


def write_workload(probe_path: Path | None) -> None:
    if probe_path is None or not probe_path.is_file():
        return
    payload = json.loads(probe_path.read_text())
    by_key: dict[tuple[str, str], dict[int, float]] = {}
    for row in payload["timing"]:
        step = float(row["fit_seconds"]) + float(row["draw_seconds"]) + float(row["score_seconds"]) + float(row["select_seconds"])
        by_key.setdefault((row["method"], row["head"]), {})[int(row["budget"])] = step
    rows = []
    for (method, head), times in sorted(by_key.items()):
        if set(times) != {40, 200, 500}:
            continue
        rows.append(
            {
                "method": method,
                "head": head,
                "seconds_at_40": f"{times[40]:.6f}",
                "seconds_at_200": f"{times[200]:.6f}",
                "seconds_at_500": f"{times[500]:.6f}",
                "fresh_trajectory_seconds": f"{integrate_step(times):.3f}",
                "extension_seconds": f"{extension_step(times):.3f}",
            }
        )
    with (DATA / "step_times.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "probe_spearman.csv").write_text(
        "method,head,budget,size,reference_size,spearman\n"
        + "\n".join(
            f"{row['method']},{row['head']},{row['budget']},{row['size']},{row['reference_size']},{row['spearman']:.6f}"
            for row in payload["spearman"]
        )
        + "\n"
    )
    (DATA / "probe_resume.csv").write_text(
        "method,head,steps,resume_at,suffix_matches_fresh\n"
        + "\n".join(
            f"{row['method']},{row['head']},{row['steps']},{row['resume_at']},{int(row['suffix_matches_fresh'])}"
            for row in payload["resume"]
        )
        + "\n"
    )
    lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Method & Head & Size vs reference & Spearman \\",
        r"\midrule",
    ]
    for row in payload["spearman"]:
        if int(row["budget"]) != 200:
            continue
        method = str(row["method"]).replace("_", r"\_")
        lines.append(
            f"{method} & {row['head']} & {row['size']} vs {row['reference_size']} & {row['spearman']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / "committee_spearman.tex").write_text("\n".join(lines))


def main() -> None:
    for directory in (IMAGES, TABLES, DATA):
        directory.mkdir(parents=True, exist_ok=True)
    write_variance_csv()
    rows = write_se_csv()
    figure_sample_size(rows)
    figure_radius_laws()
    figure_workload()
    write_design_tex()
    write_se_tex(rows)
    probe = DATA / "realpic_method_probe.json"
    write_workload(probe if probe.is_file() else None)
    print(f"wrote {IMAGES}")


if __name__ == "__main__":
    main()
