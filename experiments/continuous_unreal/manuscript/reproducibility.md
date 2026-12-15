# Reproducibility

The confirmatory numbers in this package can be recomputed from the locked trajectory JSON. The exploratory numbers can be recomputed from the later JSON. This repository contains the code, the summaries, the figures, and the tables. It does not contain the ProtoPNet weights or the 3,240 trajectory files. Those remain on the cluster under `/homes/simondn/VREAL`.

## Environment

Cluster jobs source `/homes/simondn/VREAL/experiments/study_vision/env.sh`. The sensitivity code runs with the working directory and `PYTHONPATH` rooted at `/homes/simondn/schedule_sensitivity_code`, because a working directory of `VREAL` makes `experiments` resolve to the wrong tree. The trainer import is `/homes/simondn/VREAL/dependencies/proto_rset` at commit `5e224c7c688b90012ffed921c93513740b8db749`.

The local analysis environment used for this package has matplotlib and pandas. It does not have PyTorch, so the vision tests that import the training stack cannot be collected here. Pure selection checks for the schedule and checkpoint rules were run without PyTorch.

## Locked replication

Design and inclusion rules: `experiments/continuous_unreal/replication_plan.py` and `replication_design.md`.

Training and acquisition: `train_replication.py`, `prepare_replication_bundle.py`, `run_quadratic_replication.py`, `run_quadratic_trajectories.py`.

Quadratic geometry and sampling: `src/utils/quadratic_head.py`, `src/utils/quadratic_dense.py`, `src/utils/continuous_samplers.py`, `src/utils/quadratic_acquire.py`.

Locked weights: `/homes/simondn/VREAL/models/replication/{dataset}/replicate{r}/`.

Locked trajectories: `results/study_vision_continuous/quadratic_replication/{dataset}/replicate{r}/seed{s}_{head}_{method}.json`, relative to the cluster VREAL root. A full trajectory has `query_count` 160.

Analysis: `replication_analysis.md`. The Overleaf figures and their CSV files are `experiments/continuous_unreal/overleaf_export/`. Regenerating them reads the cluster trajectories. This package copies the already generated files and adds only the descriptive gap heatmap, which is computed from `overleaf_export/aulc.csv`.

## Exploratory code

Diagnostics and the clustered pilot: `clustered_unreal_diagnostics.md`, `clustered_pilot.md`, and the scripts those notes name. Pilot JSON is in `clustered_pilot_output/`.

Schedule: `representation_schedule_sensitivity.md`, `schedule_sensitivity.py`, `train_schedule_sensitivity.py`, `run_schedule_sensitivity.py`, `summarize_schedule_sensitivity.py`, `plot_schedule_sensitivity.py`. Weights: `/homes/simondn/VREAL/models/replication_schedule_sensitivity/{dataset}/replicate{r}/`. Summaries: `results/study_vision_continuous/quadratic_replication/schedule_sensitivity/`.

Checkpoint selection: `checkpoint_selection.py`, `bundle_checkpoint_selection.py`, `run_checkpoint_selection.py`, `summarize_checkpoint_selection.py`, `plot_checkpoint_selection.py`. New features and trajectories are under `schedule_sensitivity/checkpoint_selection/`. Unchanged cells were not rewritten.

## Rebuilding the manuscript figures

From the repository root:

```bash
python3 experiments/continuous_unreal/manuscript/build_figures.py
```

The script copies the completed PDF and PNG files, copies the CSV tables, redraws the sensitivity learning curves in the locked color palette, and draws `fig_aulc_gap` from `aulc.csv`. It does not train, acquire, or read the cluster.

## Randomness

Every locked stream is SHA-256 under the prefix `vreal-replication-v1`. The trainer seed is the low 32 bits of the training stream. The 40-epoch diversity diagnostic uses `stream_seed("sensitivity-diversity", ...)`. The checkpoint diversity diagnostic uses `stream_seed("checkpoint-selection-diversity", ...)`. Neither replays the acquisition stream.

## Datasets

The loaders are the study’s dataset modules. MNIST is the LeCun, Bottou, Bengio, and Haffner digit set. USPS is the Hull handwritten-digit release. KMNIST and Fashion-MNIST are the arXiv releases cited in `references.bib`. CIFAR-10, STL-10, SVHN, Imagenette, and Imagewoof are the standard public releases used by those loaders. Bibliographic entries were added only where this session confirmed the record against Crossref, PMLR, arXiv, or the CVPR DOI. CIFAR-10, STL-10, SVHN, Imagenette, and Imagewoof are named here rather than given an unverified page range.

## Counts

Count a file as a full trajectory only when it records 160 queries. The smoke directory has 162 files with three queries and nine `stability.json` files. Adding those to the locked count produces 3,402 JSON files and is the wrong confirmatory sample. The correct counts are in `pr_record.md`.
