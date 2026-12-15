# Figure and table inventory

All figures are vector PDF and 300 dpi PNG. The CSV files behind them are in `data/`. Learning-curve colors follow the locked export: random black (`#000000`), ordinary bootstrap blue (`#0072B2`), anchored bootstrap sky blue (`#56B4E9`), margin orange (`#E69F00`), ridge leverage green (`#009E73`), and the four radii pink, vermillion, purple, and indigo (`#CC79A7`, `#D55E00`, `#882255`, `#332288`). The sensitivity curves use the four-method subset of that palette. Type is serif, and PDF fonts are embedded as outlines (`pdf.fonttype` 42).

Relative heatmaps use a red–yellow–green scale centered at zero. Green is an improvement for \(\varepsilon = 0.10\). Red is a deterioration. `fig_aulc_heatmap` is the exception: it shows the absolute accuracy area on a sequential scale. `schedule_fig_aulc_epoch4` and `schedule_fig_aulc_epoch40` are also levels, not gaps.

## Main figures

| File | Content | Source |
| --- | --- | --- |
| `figures/main/fig_accuracy_masked` | Masked learning curves | locked export, PR 24 |
| `figures/main/fig_accuracy_dense` | Dense learning curves | locked export, PR 24 |
| `figures/main/fig_aulc_heatmap` | Absolute accuracy area | locked export, PR 24 |
| `figures/main/fig_aulc_gap` | Difference of mean areas, shared zero-centered scale | `data/aulc.csv`, this package |
| `figures/main/fig_epsilon_masked` | Masked epsilon sweep | locked export, PR 24 |
| `figures/main/fig_epsilon_dense` | Dense epsilon sweep | locked export, PR 24 |
| `figures/main/fig_label_efficiency_masked` | Masked label hitting | locked export, PR 24 |
| `figures/main/fig_label_efficiency_dense` | Dense label hitting | locked export, PR 24 |
| `figures/main/fig_label_savings` | Labels saved against random | locked export, PR 24 |
| `figures/main/fig_disagreement_masked` | Masked disagreement | locked export, PR 24 |
| `figures/main/fig_disagreement_dense` | Dense disagreement | locked export, PR 24 |

## Supplementary figures

| File | Content | Phase |
| --- | --- | --- |
| `figures/supplement/fig_mse_masked`, `fig_mse_dense` | Squared-error curves | locked, outside the Holm families |
| `figures/supplement/fig_example_images` | Test inputs, not prototype patches | locked |
| `figures/supplement/diagnostic_fig_hamming_median` | Median Hamming distance | PR 37 |
| `figures/supplement/diagnostic_fig_clusters_versus_delta` | Clusters against \(\delta\) | PR 37 |
| `figures/supplement/diagnostic_fig_entropy_change` | Entropy after clustering | PR 37 |
| `figures/supplement/clustered_fig_learning_curves` | Pilot learning curves | PR 38 |
| `figures/supplement/clustered_fig_aulc_difference` | Pilot area difference | PR 38 |
| `figures/supplement/clustered_fig_clusters_and_total_variation` | Clusters and total variation | PR 38 |
| `figures/supplement/clustered_fig_first_divergence` | First departed query | PR 38 |
| `figures/supplement/clustered_fig_runtime` | Pilot runtime | PR 38 |
| `figures/supplement/schedule_fig_validation_curves` | 40-epoch validation | PR 41 |
| `figures/supplement/schedule_fig_learning_curves_masked` | Masked 4-epoch versus 40-epoch | PR 41, restyled |
| `figures/supplement/schedule_fig_learning_curves_dense` | Dense 4-epoch versus 40-epoch | PR 41, restyled |
| `figures/supplement/schedule_fig_aulc_schedule_contrast` | Change in the gap, zero-centered | PR 41 |
| `figures/supplement/schedule_fig_aulc_epoch4`, `schedule_fig_aulc_epoch40` | Area levels at each schedule | PR 41 |
| `figures/supplement/schedule_fig_predictive_diversity` | Committee diversity | PR 41 |
| `figures/supplement/schedule_fig_representation_quality` | Validation and official test | PR 41 |
| `figures/supplement/checkpoint_fig_learning_curves_masked` | Highest-validation versus last-only | PR 42, restyled |
| `figures/supplement/checkpoint_fig_learning_curves_dense` | Same, dense head | PR 42, restyled |
| `figures/supplement/checkpoint_fig_advantage_change` | Change in the gap, zero-centered | PR 42 |

The clustered and diagnostic PDFs are the files from those pull requests. Their legends predate the locked palette. The restyled sensitivity curves and the new gap figure use the palette above.

## Tables

| File | Content |
| --- | --- |
| `tables/primary_contrasts.tex` | Primary Holm family |
| `tables/sensitivity_contrasts.tex` | Seven-dataset sensitivity |
| `tables/secondary_contrasts.tex` | Secondary Holm family |
| `tables/dataset_contrasts.tex` | Unadjusted dataset intervals |
| `tables/absolute_aulc.tex` | Mean accuracy areas |
| `tables/epsilon_sweep.tex` | Four radii against random |
| `tables/squared_error.tex` | Squared error and labels saved |
| `tables/schedule_contrasts.tex` | Exploratory 40-epoch gaps |
| `tables/checkpoint_contrasts.tex` | Exploratory checkpoint gaps |
| `tables/trajectory_counts.tex` | Full-trajectory counts |

Captions are in `captions.tex`. The parent document needs `graphicx` and `booktabs`.

## Data

`data/aulc.csv`, `curves.csv`, `label_savings.csv`, `label_hitting.csv`, and `label_attainment.csv` are the locked export. `data/primary_aulc_gap_of_means.csv` is the descriptive gap. Schedule and checkpoint CSV files carry the `schedule_` and `checkpoint_` prefixes. `clustered_replicate_contrasts.csv` is the pilot.
