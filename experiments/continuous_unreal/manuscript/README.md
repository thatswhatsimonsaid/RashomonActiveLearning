# VREAL manuscript package

This directory is the Overleaf upload for the vision Rashomon study. It consolidates work that is already finished. It does not contain new experiments.

Upload the directory, or copy `figures/`, `tables/`, `captions.tex`, and `references.bib` into an Overleaf project. The narrative sources are Markdown:

- `methodology.md` — architecture, objective, ellipsoid, sampling, acquisition, design, and the line between the confirmatory study and the extensions.
- `findings.md` — each major result with the question, the evidence, the numbers, what is supported, what is not, and the pull request.
- `limitations.md` — the limits that apply across those results.
- `reproducibility.md` — code paths, cluster locations, and how to rebuild the figures.
- `pr_record.md` — pull requests 16, 22, 24, 37, 38, 40, 41, and 42, and the trajectory counts.
- `inventory.md` — figures, tables, and CSV files.

`python3 build_figures.py` recopies the completed figures and redraws the gap heatmap and the restyled sensitivity curves from the CSV files already in the repository. It does not train a ProtoPNet or acquire a label.

The locked replication is the only confirmatory analysis: 3,240 full trajectories. The later 192 full trajectories stay in the supplement.
