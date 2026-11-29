# SHAP explanation (PMData)

**Descriptive explanation: Describes the model, not causation.** SHAP shows how the fitted model uses its inputs on the rows it was fitted on; it does not say what would happen if someone's stress changed, and a large value does not mean the feature affects sleep.

- Models: random forest (lowest MAE of the five learners in E6, though not significantly better than the personal baseline there) with `TreeExplainer`, and ridge with `LinearExplainer`. Both fitted on all 16 PMData participants (1414 labelled nights), E6 settings, and explained on the same rows (in-sample, descriptive).
- The models predict the anchored target (SE minus the personal baseline), so SHAP values are in SE points relative to the baseline. Missing-value indicators the pipeline adds appear as `missing: ...` rows.
- Figures: `results/figures/shap_beeswarm_*.png|pdf` (beeswarm) and `shap_bar_*.png|pdf` (mean |SHAP|); values in `results/figures/shap_mean_abs.csv`; block comparison in `results/pmdata/SHAP_block_comparison.csv`.

## Top features by mean |SHAP|

Random forest:

| rank | feature | mean |SHAP| | share |
|---|---|---|---|
| 1 | Personal SE baseline | 0.204 | 0.30 |
| 2 | Stress z-score (own history) | 0.142 | 0.21 |
| 3 | Stress vs own past average | 0.123 | 0.18 |
| 4 | Stress, 3-day mean | 0.054 | 0.08 |
| 5 | Stress change vs yesterday | 0.052 | 0.08 |

Ridge:

| rank | feature | mean |SHAP| | share |
|---|---|---|---|
| 1 | Stress change vs yesterday | 0.216 | 0.26 |
| 2 | Personal SE baseline | 0.194 | 0.23 |
| 3 | Stress vs own past average | 0.126 | 0.15 |
| 4 | Stress yesterday | 0.121 | 0.15 |
| 5 | Stress, 3-day mean | 0.080 | 0.10 |

## Comparison with the existing block permutation importance

| model | block | SHAP, learned part | SHAP, incl. baseline anchor | permutation MAE increase | rank SHAP (baseline incl. anchor) | rank permutation |
|---|---|---|---|---|---|---|
| Random forest | personal SE baseline | 0.204 | 1.519 | 0.914 | 1 | 1 |
| Random forest | today's stress features | 0.279 | - | 0.133 | 2 | 2 |
| Random forest | yesterday's stress | 0.038 | - | 0.013 | 3 | 3 |
| Ridge | personal SE baseline | 0.194 | 1.447 | 0.786 | 1 | 1 |
| Ridge | today's stress features | 0.285 | - | 0.032 | 2 | 2 |
| Ridge | yesterday's stress | 0.128 | - | 0.019 | 3 | 3 |

Permutation importance is the existing in-sample block importance (`app.pipeline.IMPORTANCE_BLOCKS`, 10 repeats): MAE increase when a block is shuffled. SHAP columns are the block's mean |summed SHAP|; the 'incl. baseline anchor' column adds the anchor's deviation from its mean, which is what the permutation importance of the baseline block implicitly shuffles.

At block level the two methods rank the inputs identically for both models (random forest: personal SE baseline > today's stress features > yesterday's stress; ridge: personal SE baseline > today's stress features > yesterday's stress). The baseline block only comes first because shuffling it also shuffles the baseline the target is anchored to; if only the part the model learns is counted (the first SHAP column), today's stress features (0.28 SE points mean |SHAP|) carry more of the learned signal than the baseline feature (0.20), but both are small next to the typical error of about 2 SE points. Within the stress features the models disagree on which single feature matters most (Random forest: stress z-score (own history); Ridge: stress change vs yesterday); the stress features overlap heavily (for example the z-score is the deviation from one's own average divided by a person-specific SD), so the credit is split differently by each model, feature-level ranks are unstable and the block-level comparison is the more trustworthy one.
