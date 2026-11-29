# E6: five-model comparison (synthetic)

Leave-one-participant-out evaluation on identical folds for every model; 48 held-out participants (3 dataset run(s), seeds [42, 43, 44]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than ensemble; the simplest of the tied models is ridge.

Tied set (not significantly worse than ensemble): ensemble, ridge, mlp. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.974 | 4.009 | 0.352 | -0.064 | 0.799 | 0.897 | 12.281 | 0.000 | 0.000 | 0.368 | 6.021 |
| last_night | 3.330 | 4.558 | 0.166 | -0.362 | 0.798 | 0.898 | 14.212 | 0.000 | 0.000 | 0.388 | 7.354 |
| ridge | 2.734 | 3.665 | 0.459 | 0.058 | 0.856 | 0.898 | 11.228 | 0.001 | 1.674 | 1.413 | 3.521 |
| mixed_effects | 3.394 | 4.438 | 0.216 | -1.467 | 0.746 | 0.903 | 13.591 | 0.001 | 1.675 | 16.134 | 5.146 |
| mixed_effects_anchored (post-hoc) | 2.726 | 3.655 | 0.462 | 0.065 | 0.856 | 0.900 | 11.277 | 0.001 | 1.685 | 21.292 |  |
| random_forest | 2.730 | 3.670 | 0.458 | 0.077 | 0.852 | 0.897 | 11.449 | 0.029 | 1.556 | 42.608 | 3.458 |
| hgb_monotone | 2.833 | 3.780 | 0.424 | 0.017 | 0.841 | 0.900 | 11.913 | 0.000 | 1.785 | 36.161 | 4.979 |
| mlp | 2.708 | 3.652 | 0.462 | 0.100 | 0.854 | 0.899 | 11.352 | 0.000 | 1.520 | 16.948 | 2.708 |
| ensemble | 2.707 | 3.644 | 0.465 | 0.094 | 0.855 | 0.897 | 11.224 | 0.000 | 1.591 | 118.900 | 2.812 |

Friedman test across the 8 pre-specified models over 48 participants: chi2 = 153.66, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.357 | 0.0000 | 0.0000 | 0.288 | 0.426 |
| ridge | -0.241 | 0.0000 | 0.0000 | -0.310 | -0.171 |
| mixed_effects | 0.412 | 0.4124 | 0.4124 | 0.080 | 0.785 |
| random_forest | -0.243 | 0.0000 | 0.0000 | -0.306 | -0.185 |
| hgb_monotone | -0.141 | 0.0003 | 0.0006 | -0.211 | -0.073 |
| mlp | -0.266 | 0.0000 | 0.0000 | -0.319 | -0.212 |
| ensemble | -0.266 | 0.0000 | 0.0000 | -0.329 | -0.207 |

## Each model vs the lowest-MAE model (ensemble)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| personal_baseline | 0.266 | 0.0000 | 0.0000 |
| last_night | 0.624 | 0.0000 | 0.0000 |
| ridge | 0.025 | 0.0284 | 0.0568 |
| mixed_effects | 0.679 | 0.0000 | 0.0000 |
| random_forest | 0.023 | 0.0016 | 0.0047 |
| hgb_monotone | 0.125 | 0.0000 | 0.0000 |
| mlp | 0.001 | 0.4731 | 0.4731 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 48 folds: mean -0.66 (range -0.99 to -0.03); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | -0.248 | 0.0000 | 0.0000 | -0.314 | -0.181 |
| mixed_effects | mixed_effects_anchored | -0.661 | 0.0000 | 0.0000 | -0.993 | -0.363 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 48 folds (slope = 48); random-slope SD on stress_dev averaged 0.849 SE points per stress level (range 0.374 to 2.687); intercept-slope correlation averaged 0.86.  
`mixed_effects_anchored`: structure used in 48 folds (slope = 48); random-slope SD on stress_dev averaged 0.699 SE points per stress level (range 0.362 to 1.188); intercept-slope correlation averaged 0.25.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Ensemble calibration shortcut.** The ensemble's conformal intervals reuse the inner out-of-fold member predictions instead of refitting the whole stack for calibration. The NNLS weights were fitted on those same predictions (5 parameters), so the calibration residuals are slightly optimistic and the intervals may be a little too narrow. Ensemble 90% coverage: 0.897 (target 0.90).
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p < 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).
- Synthetic runs pool the held-out participants of all seeds as independent units.
