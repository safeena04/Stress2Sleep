# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 16 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, ridge, mixed_effects, random_forest, hgb_monotone, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.171 | 2.874 | 0.257 | -0.300 | 0.775 | 0.899 | 9.000 | 0.000 | 0.000 | 0.368 | 3.281 |
| last_night | 2.844 | 3.735 | -0.255 | -1.028 | 0.715 | 0.900 | 12.029 | 0.000 | 0.000 | 0.360 | 7.656 |
| ridge | 2.192 | 2.886 | 0.251 | -0.274 | 0.768 | 0.901 | 9.184 | 0.459 | 0.077 | 1.364 | 3.562 |
| mixed_effects | 2.748 | 3.523 | -0.116 | -0.591 | 0.284 | 0.899 | 11.375 | 0.342 | 0.069 | 15.824 | 5.375 |
| mixed_effects_anchored (post-hoc) | 2.180 | 2.894 | 0.247 | -0.313 | 0.773 | 0.900 | 9.098 | 0.622 | 0.033 | 22.480 |  |
| random_forest | 2.188 | 2.876 | 0.256 | -0.265 | 0.774 | 0.902 | 9.160 | 0.936 | -0.009 | 41.901 | 3.750 |
| hgb_monotone | 2.268 | 2.967 | 0.209 | -0.321 | 0.742 | 0.907 | 9.657 | 0.000 | 0.497 | 34.731 | 5.000 |
| mlp | 2.196 | 2.888 | 0.250 | -0.276 | 0.774 | 0.905 | 9.151 | 0.465 | 0.142 | 11.703 | 3.875 |
| ensemble | 2.193 | 2.881 | 0.254 | -0.256 | 0.767 | 0.900 | 9.091 | 0.530 | 0.096 | 127.661 | 3.500 |

Friedman test across the 8 pre-specified models over 16 participants: chi2 = 40.82, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.624 | 0.0007 | 0.0046 | 0.502 | 0.735 |
| ridge | -0.027 | 0.1928 | 0.5784 | -0.134 | 0.033 |
| mixed_effects | 0.220 | 0.0443 | 0.2659 | -0.533 | 0.786 |
| random_forest | -0.047 | 0.9399 | 1.0000 | -0.202 | 0.039 |
| hgb_monotone | 0.015 | 0.0577 | 0.2884 | -0.199 | 0.146 |
| mlp | -0.018 | 0.0833 | 0.3330 | -0.129 | 0.044 |
| ensemble | -0.046 | 0.8209 | 1.0000 | -0.198 | 0.043 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.624 | 0.0007 | 0.0046 |
| ridge | -0.027 | 0.1928 | 0.5784 |
| mixed_effects | 0.220 | 0.0443 | 0.2659 |
| random_forest | -0.047 | 0.9399 | 1.0000 |
| hgb_monotone | 0.015 | 0.0577 | 0.2884 |
| mlp | -0.018 | 0.0833 | 0.3330 |
| ensemble | -0.046 | 0.8209 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -1.08 (range -1.17 to -0.99); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.007 | 0.0739 | 0.1013 | -0.004 | 0.017 |
| mixed_effects | mixed_effects_anchored | -0.213 | 0.0507 | 0.1013 | -0.781 | 0.531 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.217 SE points per stress level (range 0.094 to 0.537); intercept-slope correlation averaged -0.22.  
`mixed_effects_anchored`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.223 SE points per stress level (range 0.149 to 0.354); intercept-slope correlation averaged -0.93.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Ensemble calibration shortcut.** The ensemble's conformal intervals reuse the inner out-of-fold member predictions instead of refitting the whole stack for calibration. The NNLS weights were fitted on those same predictions (5 parameters), so the calibration residuals are slightly optimistic and the intervals may be a little too narrow. Ensemble 90% coverage: 0.900 (target 0.90).
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p < 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).
