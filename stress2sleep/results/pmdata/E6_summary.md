# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 16 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, ridge, random_forest, hgb_monotone, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.171 | 2.862 | 0.269 | -0.087 | 0.780 | 0.900 | 8.958 | 0.000 | 0.000 | 0.359 | 2.969 |
| last_night | 2.844 | 3.723 | -0.236 | -0.813 | 0.718 | 0.900 | 11.969 | 0.000 | 0.000 | 0.339 | 7.719 |
| ridge | 2.192 | 2.878 | 0.261 | -0.100 | 0.774 | 0.897 | 9.065 | 0.720 | -0.017 | 1.318 | 3.688 |
| mixed_effects | 2.510 | 3.260 | 0.052 | -0.323 | 0.613 | 0.902 | 10.497 | 0.677 | -0.066 | 18.279 | 5.125 |
| mixed_effects_anchored (post-hoc) | 2.181 | 2.882 | 0.259 | -0.110 | 0.777 | 0.900 | 9.054 | 0.801 | -0.042 | 19.393 |  |
| random_forest | 2.193 | 2.871 | 0.265 | -0.102 | 0.778 | 0.901 | 9.115 | 0.965 | -0.059 | 42.272 | 3.562 |
| hgb_monotone | 2.257 | 2.969 | 0.214 | -0.177 | 0.746 | 0.907 | 9.664 | 0.000 | 0.435 | 35.658 | 5.062 |
| mlp | 2.230 | 2.927 | 0.236 | -0.134 | 0.759 | 0.905 | 9.188 | 0.695 | 0.053 | 11.980 | 4.562 |
| ensemble | 2.205 | 2.893 | 0.253 | -0.109 | 0.764 | 0.898 | 9.058 | 0.789 | -0.011 | 107.589 | 3.312 |

Friedman test across the 8 pre-specified models over 16 participants: chi2 = 43.67, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.603 | 0.0007 | 0.0046 | 0.471 | 0.722 |
| ridge | 0.015 | 0.1046 | 0.3138 | -0.003 | 0.032 |
| mixed_effects | 0.282 | 0.0076 | 0.0381 | 0.090 | 0.564 |
| random_forest | -0.004 | 0.5619 | 0.9908 | -0.064 | 0.040 |
| hgb_monotone | 0.087 | 0.0131 | 0.0524 | 0.027 | 0.151 |
| mlp | 0.062 | 0.0042 | 0.0251 | 0.027 | 0.099 |
| ensemble | 0.020 | 0.4954 | 0.9908 | -0.020 | 0.060 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.603 | 0.0007 | 0.0046 |
| ridge | 0.015 | 0.1046 | 0.3138 |
| mixed_effects | 0.282 | 0.0076 | 0.0381 |
| random_forest | -0.004 | 0.5619 | 0.9908 |
| hgb_monotone | 0.087 | 0.0131 | 0.0524 |
| mlp | 0.062 | 0.0042 | 0.0251 |
| ensemble | 0.020 | 0.4954 | 0.9908 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -0.85 (range -1.09 to -0.35); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.008 | 0.1167 | 0.1167 | -0.009 | 0.026 |
| mixed_effects | mixed_effects_anchored | -0.273 | 0.0182 | 0.0365 | -0.554 | -0.075 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.746 SE points per stress level (range 0.085 to 2.369); intercept-slope correlation averaged -0.11.  
`mixed_effects_anchored`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.380 SE points per stress level (range 0.131 to 0.912); intercept-slope correlation averaged -0.73.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Ensemble calibration shortcut.** The ensemble's conformal intervals reuse the inner out-of-fold member predictions instead of refitting the whole stack for calibration. The NNLS weights were fitted on those same predictions (5 parameters), so the calibration residuals are slightly optimistic and the intervals may be a little too narrow. Ensemble 90% coverage: 0.898 (target 0.90).
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p < 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).
