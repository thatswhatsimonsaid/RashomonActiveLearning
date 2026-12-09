# Quadratic-UNREAL figure export

These files are drawn from the completed nine-dataset replication: 3,240 saved trajectories, budgets 40 through 200, both heads, nine acquisition methods. The script does not train a model or change ε = 0.10.

Regenerate on the cluster, from `/homes/simondn/VREAL`, with the project environment:

```bash
python -m experiments.continuous_unreal.export_overleaf_figures --root /homes/simondn/VREAL
```

The command writes `results/study_vision_continuous/quadratic_replication/overleaf_export/`. Copy that directory here when the Overleaf package is refreshed. The raw trajectory JSON stays where the jobs wrote it.

## Aggregation

Each plotted point averages the five active-learning seeds inside one representation, then averages the four representation means. A dataset stays in the figure when every representation has at least three seeds. All nine datasets meet that rule.

## Uncertainty

The shaded ribbons, and the `ci95_low` / `ci95_high` columns, are pointwise 95% Student-t intervals across the four representation means. The critical value is t with 3 degrees of freedom, 3.182. A ribbon at one label count does not cover the whole path.

No simultaneous band over labels 40–200 is drawn. The locked estimand is the scalar accuracy AULC, and four representations do not support a useful Bonferroni band across 161 budgets.

Ribbons are drawn for random, ordinary bootstrap, and Quadratic ε = 0.10. The other methods are means only. Every method’s interval is still in the CSV. Attainment ribbons on the figure are truncated to [0, 1]; `label_attainment.csv` keeps the untruncated interval.

## What each figure shows

| File | Content |
| --- | --- |
| `fig_accuracy_masked` | 3×3 test-accuracy curves, masked head |
| `fig_accuracy_dense` | The same panel for the dense head |
| `fig_epsilon_masked`, `fig_epsilon_dense` | ε in {0.05, 0.10, 0.20, 0.50}, plus random and ordinary bootstrap |
| `fig_aulc_heatmap` | Accuracy AULC by dataset and method, both heads |
| `fig_label_efficiency_masked`, `fig_label_efficiency_dense` | Fraction of seeds that have reached the prespecified target |
| `fig_label_savings` | ε = 0.10 hitting label subtracted from the random hitting label |
| `fig_mse_masked`, `fig_mse_dense` | Test squared error of the ridge scores |
| `fig_disagreement_masked`, `fig_disagreement_dense` | Mean pairwise vote disagreement |
| `fig_example_images` | One official-test image per class, at the 56×56 model input |

Each figure is a vector PDF and a 300 dpi PNG. Text in the PDF is editable (`pdf.fonttype` 42).

## Label efficiency

For each seed the target is the random arm’s accuracy at 40 labels plus half of its rise through 200 labels. If the random arm does not rise, the target is its accuracy at 200. The hitting label is the first budget at or above that target. A trajectory that never crosses scores 201. Positive labels saved means ε = 0.10 hits sooner than the named baseline. This is the definition already used in the locked summary.

## Disagreement

Disagreement is recorded when a committee is scored, at labels 40 through 199, for ordinary bootstrap, anchored bootstrap, and the four quadratic tolerances. The final record at 200 labels has no committee score. Random, margin, and ridge leverage have no committee, so they have no disagreement curve. Those series are omitted rather than filled in.

## Prototypes

Learned prototype image patches were not written during training. Each replicate directory contains the `VanillaProtoPNet` checkpoint and `split.json` only. `fig_example_images` shows official-test inputs. It is not a prototype visualization.

## Tables

`curves.csv` holds the plotted accuracy, squared-error, and disagreement means. `aulc.csv` holds the heatmap numbers. `label_hitting.csv`, `label_attainment.csv`, and `label_savings.csv` hold the threshold summaries. `NOTES.txt` repeats the interval definition next to the generated files.
