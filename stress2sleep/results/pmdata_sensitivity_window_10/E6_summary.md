# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 16 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, ridge, random_forest, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.159 | 2.849 | 0.264 | -0.071 | 0.774 | 0.899 | 8.969 | 0.000 | 0.000 | 0.555 | 2.969 |
| last_night | 2.828 | 3.710 | -0.248 | -0.837 | 0.715 | 0.899 | 11.906 | 0.000 | 0.000 | 0.751 | 7.719 |
| ridge | 2.178 | 2.862 | 0.257 | -0.080 | 0.769 | 0.900 | 9.095 | 0.482 | 0.076 | 2.458 | 3.375 |
| mixed_effects | 2.468 | 3.221 | 0.059 | -0.281 | 0.635 | 0.906 | 10.576 | 0.572 | 0.017 | 33.653 | 5.438 |
| mixed_effects_anchored (post-hoc) | 2.172 | 2.870 | 0.253 | -0.088 | 0.772 | 0.897 | 9.029 | 0.634 | 0.058 | 34.152 |  |
| random_forest | 2.178 | 2.854 | 0.261 | -0.079 | 0.773 | 0.900 | 9.091 | 0.931 | 0.006 | 108.998 | 3.688 |
| hgb_monotone | 2.266 | 2.961 | 0.205 | -0.163 | 0.740 | 0.900 | 9.528 | 0.000 | 0.492 | 69.699 | 5.312 |
| mlp | 2.206 | 2.883 | 0.246 | -0.097 | 0.770 | 0.901 | 9.157 | 0.517 | 0.140 | 16.525 | 4.312 |
| ensemble | 2.173 | 2.848 | 0.265 | -0.071 | 0.774 | 0.900 | 9.058 | 0.634 | 0.087 | 260.825 | 3.188 |

Friedman test across the 8 pre-specified models over 16 participants: chi2 = 47.84, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.618 | 0.0007 | 0.0046 | 0.498 | 0.729 |
| ridge | 0.011 | 0.2114 | 0.6343 | -0.007 | 0.029 |
| mixed_effects | 0.262 | 0.0052 | 0.0258 | 0.071 | 0.543 |
| random_forest | -0.013 | 0.8603 | 1.0000 | -0.088 | 0.039 |
| hgb_monotone | 0.107 | 0.0042 | 0.0251 | 0.048 | 0.170 |
| mlp | 0.043 | 0.0214 | 0.0856 | 0.013 | 0.076 |
| ensemble | 0.004 | 0.8209 | 1.0000 | -0.022 | 0.032 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.618 | 0.0007 | 0.0046 |
| ridge | 0.011 | 0.2114 | 0.6343 |
| mixed_effects | 0.262 | 0.0052 | 0.0258 |
| random_forest | -0.013 | 0.8603 | 1.0000 |
| hgb_monotone | 0.107 | 0.0042 | 0.0251 |
| mlp | 0.043 | 0.0214 | 0.0856 |
| ensemble | 0.004 | 0.8209 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -0.82 (range -1.09 to -0.39); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.007 | 0.0110 | 0.0220 | -0.011 | 0.020 |
| mixed_effects | mixed_effects_anchored | -0.256 | 0.0131 | 0.0220 | -0.534 | -0.065 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.985 SE points per stress level (range 0.116 to 2.378); intercept-slope correlation averaged -0.01.  
`mixed_effects_anchored`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.295 SE points per stress level (range 0.149 to 0.889); intercept-slope correlation averaged -0.86.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Ensemble calibration shortcut.** The ensemble's conformal intervals reuse the inner out-of-fold member predictions instead of refitting the whole stack for calibration. The NNLS weights were fitted on those same predictions (5 parameters), so the calibration residuals are slightly optimistic and the intervals may be a little too narrow. Ensemble 90% coverage: 0.900 (target 0.90).
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p < 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).
