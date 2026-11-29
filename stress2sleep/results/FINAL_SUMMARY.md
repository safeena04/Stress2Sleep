# Stress2Sleep: final results summary

> **Data-definition correction (added later).** All PMData numbers in this file, except the last section, were produced before the night-filter correction described in the last section ("Data-definition correction: what counts as a night"), which also gives a before/after table. Synthetic results are not affected. The pre-correction PMData files are kept in `results/pmdata_before_night_filter/` (figures in `results/figures_before_night_filter/`, this file's earlier version in `FINAL_SUMMARY_before_night_filter.md`).

All tables below use one protocol: **leave-one-participant-out** (one fold per person; every model on the same folds). Synthetic runs pool the held-out participants of seeds 42, 43 and 44 (48 people) for E6 and E7; E1 to E5 on synthetic data report mean and SD over the 3 seeds. The one exception is E3, which keeps its explicit 8-fold cap and was **not** rerun. The earlier 10-fold tables are kept next to the new ones as `*_10fold_legacy.csv` / `.json`, and are not comparable with these. Full run log: `results/run_log_task6.txt`. 'Better' means a paired test over participants with Holm-adjusted p < 0.05; otherwise it is a tie and the simpler model is preferred. What-if gains and importances describe the model, not a causal effect of stress on sleep.

## Main findings in plain words

**On the real data (PMData, 16 people), nothing beats simply predicting that tonight will look like the person's own recent average.** That personal baseline has an MAE of 2.17 SE points. Ridge (2.19), random forest (2.19), the MLP (2.20), the ensemble (2.19) and the monotone boosting model (2.27) are all statistically tied with it (every Holm-adjusted p is 0.26 or higher). The only clear difference is that using last night's SE alone is worse (2.84, p = 0.005). Adding today's stress to the baseline moves the stress effect estimate by only about 0.08 SE points per stress level for ridge, and the permutation test cannot separate it from noise (p = 0.30 for ridge, 0.75 for boosting). So with this sample we cannot say that stress helps forecast next-night sleep efficiency. This is a statement about 16 people and about what a model predicts, not proof that stress does not affect sleep.

**On synthetic data where a stress effect was built in, the pipeline works as intended.** There, ridge, random forest, MLP and the ensemble all beat the personal baseline (each by about 0.24 to 0.27 MAE, Holm p < 0.001) and recover a stress effect of roughly 1.5 to 1.8 SE points per level against a true value of about 1.5. With the stress effect switched off, the estimated effect falls to about zero for ridge and unconstrained boosting (the monotone boosting model still shows a positive 0.39 there, a known bias of its constraint). The permutation test is significant for every real-effect run and not for any null run. So the method can find a stress effect when one exists, which makes the PMData null result more informative. On the synthetic data the ensemble, the MLP, ridge and random forest are roughly tied for best, and ridge is the simplest of them.

**Weighting the training nights did not help.** Giving poor nights more weight, or weighting balanced, made the forecasts significantly worse on PMData for ridge (poor-night weights only), boosting and random forest (Holm p between 0.0008 and 0.011). The EWMA and shrunk personal baselines did not significantly change anything on PMData. The one 'significant improvement' on synthetic data (ridge with balanced weights) is 0.001 MAE, which is practically zero.

**Mixed-effects.** The pre-specified `mixed_effects` model does poorly (PMData MAE 2.75). It is kept as specified, with the reason in the E6 section below. Its post-hoc variant, `mixed_effects_anchored`, is on par with the baseline on PMData and with the best models on synthetic data, but it is exploratory and was added after seeing the first model's result.

**Caveats.** 16 real people is a small sample, so ties here mean 'not enough evidence', not 'no difference'. The ensemble's interval calibration uses a shortcut that is slightly optimistic; its 90% coverage came out at the nominal level on both sources (see E6). Within-person R2 is negative for most models on PMData because it is computed per person in leave-one-person-out folds against that person's own mean.

---

# Part 1: PMData (real data, 16 participants)

## E1: benchmark (PMData)

| model | MAE | R2 | AUROC SE<85 | cov90 | est. gain (-1 stress) |
|---|---|---|---|---|---|
| Population mean | 2.674 | -0.053 |  | 0.897 | 0.000 |
| Personal baseline (past nights) | 2.171 | 0.257 | 0.775 | 0.899 | 0.000 |
| Last night's SE | 2.844 | -0.255 | 0.715 | 0.900 | 0.000 |
| Ridge, stress + baseline | 2.192 | 0.251 | 0.768 | 0.901 | 0.077 |
| Boosting, unconstrained | 2.318 | 0.169 | 0.722 | 0.903 | -0.186 |
| Boosting, monotone, stress only | 2.749 | -0.123 | 0.366 | 0.891 | 0.571 |
| Boosting, monotone, absolute target | 2.264 | 0.207 | 0.743 | 0.908 | 0.538 |
| Boosting, monotone (main) | 2.268 | 0.209 | 0.742 | 0.907 | 0.497 |
| Boosting, monotone, full context | 2.324 | 0.184 | 0.735 | 0.908 | 0.391 |

## E4: real + synthetic augmentation (PMData)

| variant | model | MAE | R2 | est. gain (-1 stress) |
|---|---|---|---|---|
| Real only | Ridge | 2.192 | 0.251 | 0.077 |
| Real only | Boosting, monotone | 2.268 | 0.209 | 0.497 |
| Real + synthetic (1:1) | Ridge | 2.180 | 0.255 | 0.054 |
| Real + synthetic (1:1) | Boosting, monotone | 2.238 | 0.212 | 0.352 |
| Real + synthetic (1:3) | Ridge | 2.185 | 0.256 | 0.195 |
| Real + synthetic (1:3) | Boosting, monotone | 2.243 | 0.205 | 0.366 |
| Synthetic only, 3x (TSTR) | Ridge | 2.189 | 0.255 | 0.242 |
| Synthetic only, 3x (TSTR) | Boosting, monotone | 2.264 | 0.196 | 0.410 |

## E5: stress permutation test (PMData)

Observed gain = predicted SE change for 1 level less stress (a model quantity, not causal). Null = the same pipeline with stress shuffled within participant (19 permutations, so the smallest possible p is 0.05).

| condition | model | seed | observed_gain | null_mean_gain | excess_gain | p_value | n_perm |
|---|---|---|---|---|---|---|---|
| PMData | Ridge | 0 | 0.077 | 0.002 | 0.074 | 0.30 | 19 |
| PMData | Boosting, monotone | 0 | 0.497 | 0.531 | -0.035 | 0.75 | 19 |

## E6: model comparison (PMData)

**Verdict: No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.**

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

Each model vs the personal baseline (negative = better; Wilcoxon over participants, Holm-adjusted):

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.624 | 0.0007 | 0.0046 | 0.502 | 0.735 |
| ridge | -0.027 | 0.1928 | 0.5784 | -0.134 | 0.033 |
| mixed_effects | 0.220 | 0.0443 | 0.2659 | -0.533 | 0.786 |
| random_forest | -0.047 | 0.9399 | 1.0000 | -0.202 | 0.039 |
| hgb_monotone | 0.015 | 0.0577 | 0.2884 | -0.199 | 0.146 |
| mlp | -0.018 | 0.0833 | 0.3330 | -0.129 | 0.044 |
| ensemble | -0.046 | 0.8209 | 1.0000 | -0.198 | 0.043 |

`mixed_effects_anchored` is **post-hoc** and outside the pre-specified verdict, the Friedman test and the ensemble. Compared with the personal baseline and with `mixed_effects`:

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.007 | 0.0739 | 0.1013 | -0.004 | 0.017 |
| mixed_effects | mixed_effects_anchored | -0.213 | 0.0507 | 0.1013 | -0.781 | 0.531 |

`mixed_effects` (pre-specified, reported as specified): a new person is predicted from fixed effects only, and the random intercept pushes the baseline's coefficient toward -1, which means the baseline is ignored. Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -1.08 (range -1.17 to -0.99); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

Ensemble calibration shortcut (limitation): the conformal intervals reuse the inner out-of-fold member predictions, so they can be slightly too narrow. Ensemble 90% coverage = 0.900 (flag threshold 0.88: not triggered).

## E7: does weighting help? (PMData)

Main tier only (pre-declared settings). Each setting is compared with the same model unweighted; MAE diff = per-participant mean difference (negative = better), so it can differ a little from the pooled MAE column. The sensitivity grid (not pre-declared) is in `results/pmdata/E7_summary.md`.

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.192 |  |  |  |  |  | 0.772 |  | 0.251 | reference |
| ewm_H7 | 2.198 | -0.002 | -0.055 | 0.040 | 0.5966 | 0.5966 | 0.784 | 0.012 | 0.255 | no significant change |
| shrunk_k7 | 2.180 | -0.272 | -0.816 | 0.013 | 0.0739 | 0.2217 | 0.772 | -0.000 | 0.259 | no significant change |
| balanced | 2.370 | 0.145 | 0.014 | 0.311 | 0.1591 | 0.3181 | 0.709 | -0.063 | 0.131 | no significant change |
| poor_nights_lambda1 | 2.296 | 0.127 | 0.071 | 0.189 | 0.0006 | 0.0023 | 0.767 | -0.005 | 0.215 | hurt |
| poor_nights_lambda2 | 2.433 | 0.259 | 0.180 | 0.333 | 0.0002 | 0.0008 | 0.763 | -0.008 | 0.152 | hurt |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.268 |  |  |  |  |  | 0.746 |  | 0.209 | reference |
| ewm_H7 | 2.290 | 0.038 | -0.027 | 0.108 | 0.3484 | 0.6968 | 0.771 | 0.025 | 0.201 | no significant change |
| shrunk_k7 | 2.283 | -0.225 | -0.741 | 0.058 | 0.8603 | 0.8603 | 0.763 | 0.017 | 0.194 | no significant change |
| balanced | 2.474 | 0.181 | 0.078 | 0.279 | 0.0017 | 0.0084 | 0.709 | -0.037 | 0.062 | hurt |
| poor_nights_lambda1 | 2.429 | 0.151 | 0.036 | 0.249 | 0.0034 | 0.0107 | 0.720 | -0.026 | 0.126 | hurt |
| poor_nights_lambda2 | 2.541 | 0.276 | 0.138 | 0.413 | 0.0027 | 0.0107 | 0.721 | -0.026 | 0.056 | hurt |

### random_forest

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.188 |  |  |  |  |  | 0.778 |  | 0.256 | reference |
| ewm_H7 | 2.198 | 0.013 | -0.013 | 0.043 | 0.4637 | 0.9275 | 0.789 | 0.011 | 0.254 | no significant change |
| shrunk_k7 | 2.192 | -0.225 | -0.719 | 0.034 | 0.8999 | 0.9275 | 0.776 | -0.002 | 0.257 | no significant change |
| balanced | 2.325 | 0.111 | 0.032 | 0.213 | 0.0021 | 0.0064 | 0.740 | -0.038 | 0.169 | hurt |
| poor_nights_lambda1 | 2.272 | 0.096 | 0.051 | 0.135 | 0.0010 | 0.0040 | 0.777 | -0.001 | 0.228 | hurt |
| poor_nights_lambda2 | 2.369 | 0.192 | 0.124 | 0.258 | 0.0004 | 0.0021 | 0.777 | -0.001 | 0.179 | hurt |

- Settings that significantly lowered MAE (main tier): none.
- Settings that significantly raised MAE (main tier): ridge / poor_nights_lambda1 (+0.127, Holm p = 0.0023); ridge / poor_nights_lambda2 (+0.259, Holm p = 0.0008); hgb_monotone / balanced (+0.181, Holm p = 0.0084); hgb_monotone / poor_nights_lambda1 (+0.151, Holm p = 0.0107); hgb_monotone / poor_nights_lambda2 (+0.276, Holm p = 0.0107); random_forest / balanced (+0.111, Holm p = 0.0064); random_forest / poor_nights_lambda1 (+0.096, Holm p = 0.0040); random_forest / poor_nights_lambda2 (+0.192, Holm p = 0.0021).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

---

# Part 2: Synthetic data (known truth; 3 seeds x 16 participants)

## E1: benchmark (synthetic, mean over seeds)

| model | MAE | R2 | AUROC SE<85 | cov90 | est. gain (-1 stress) |
|---|---|---|---|---|---|
| Population mean | 3.963 | -0.053 |  | 0.897 | 0.000 |
| Personal baseline (past nights) | 2.974 | 0.352 | 0.799 | 0.897 | 0.000 |
| Last night's SE | 3.330 | 0.166 | 0.798 | 0.898 | 0.000 |
| Ridge, stress + baseline | 2.734 | 0.460 | 0.856 | 0.898 | 1.674 |
| Boosting, unconstrained | 2.863 | 0.405 | 0.834 | 0.899 | 1.514 |
| Boosting, monotone, stress only | 3.839 | -0.001 | 0.603 | 0.899 | 1.961 |
| Boosting, monotone, absolute target | 2.889 | 0.392 | 0.830 | 0.903 | 1.715 |
| Boosting, monotone (main) | 2.833 | 0.424 | 0.841 | 0.900 | 1.785 |
| Boosting, monotone, full context | 2.750 | 0.449 | 0.851 | 0.902 | 1.534 |

True stress gain is about 1.53 per level. Absolute error of each model's estimated effect:

| model | abs. error of estimated gain | true gain |
|---|---|---|
| Population mean | 1.529 | 1.529 |
| Personal baseline (past nights) | 1.529 | 1.529 |
| Last night's SE | 1.529 | 1.529 |
| Ridge, stress + baseline | 0.145 | 1.529 |
| Boosting, unconstrained | 0.066 | 1.529 |
| Boosting, monotone, stress only | 0.432 | 1.529 |
| Boosting, monotone, absolute target | 0.193 | 1.529 |
| Boosting, monotone (main) | 0.256 | 1.529 |
| Boosting, monotone, full context | 0.146 | 1.529 |

## E2: null control (synthetic, stress has no effect)

| model | est. gain (should be 0) | SD | MAE increase, stress block removed | MAE increase, baseline block removed |
|---|---|---|---|---|
| Ridge | 0.039 | 0.066 | 0.001 | 1.333 |
| Boosting, unconstrained | -0.052 | 0.122 | -0.031 | 1.205 |
| Boosting, monotone | 0.388 | 0.128 | 0.009 | 1.126 |

## E3: sample size (synthetic; not rerun, still 8-fold)

| participants | model | R2 | MAE | R2 gain over baseline | abs. error of effect |
|---|---|---|---|---|---|
| 8 | Ridge | 0.356 | 2.809 | 0.129 | 0.158 |
| 8 | Boosting, monotone | 0.295 | 2.965 | 0.068 | 0.230 |
| 16 | Ridge | 0.459 | 2.733 | 0.107 | 0.150 |
| 16 | Boosting, monotone | 0.428 | 2.827 | 0.076 | 0.249 |
| 32 | Ridge | 0.525 | 2.660 | 0.096 | 0.096 |
| 32 | Boosting, monotone | 0.509 | 2.683 | 0.080 | 0.220 |
| 64 | Ridge | 0.512 | 2.644 | 0.103 | 0.085 |
| 64 | Boosting, monotone | 0.504 | 2.654 | 0.095 | 0.186 |

## E4: real + synthetic augmentation (synthetic)

| variant | model | MAE | R2 | est. gain (-1 stress) |
|---|---|---|---|---|
| Real only | Ridge | 3.097 | 0.355 | 1.530 |
| Real only | Boosting, monotone | 3.194 | 0.317 | 1.476 |
| Real + synthetic (1:1) | Ridge | 3.101 | 0.360 | 1.706 |
| Real + synthetic (1:1) | Boosting, monotone | 3.182 | 0.333 | 1.726 |
| Real + synthetic (1:3) | Ridge | 3.100 | 0.362 | 1.798 |
| Real + synthetic (1:3) | Boosting, monotone | 3.143 | 0.350 | 1.823 |
| Synthetic only, 3x (TSTR) | Ridge | 3.121 | 0.357 | 1.885 |
| Synthetic only, 3x (TSTR) | Boosting, monotone | 3.225 | 0.319 | 2.127 |

## E5: stress permutation test (synthetic)

| condition | model | seed | observed_gain | null_mean_gain | excess_gain | p_value | n_perm |
|---|---|---|---|---|---|---|---|
| No effect (null) | Ridge | 42 | -0.036 | -0.000 | -0.036 | 0.60 | 19 |
| No effect (null) | Boosting, monotone | 42 | 0.298 | 0.394 | -0.095 | 0.90 | 19 |
| No effect (null) | Ridge | 43 | 0.087 | -0.029 | 0.116 | 0.10 | 19 |
| No effect (null) | Boosting, monotone | 43 | 0.330 | 0.347 | -0.016 | 0.60 | 19 |
| No effect (null) | Ridge | 44 | 0.067 | -0.013 | 0.080 | 0.30 | 19 |
| No effect (null) | Boosting, monotone | 44 | 0.534 | 0.442 | 0.092 | 0.20 | 19 |
| Real effect | Ridge | 42 | 1.682 | 0.019 | 1.663 | 0.05 | 19 |
| Real effect | Boosting, monotone | 42 | 1.670 | 0.458 | 1.212 | 0.05 | 19 |
| Real effect | Ridge | 43 | 1.590 | 0.014 | 1.576 | 0.05 | 19 |
| Real effect | Boosting, monotone | 43 | 1.700 | 0.418 | 1.282 | 0.05 | 19 |
| Real effect | Ridge | 44 | 1.750 | 0.007 | 1.742 | 0.05 | 19 |
| Real effect | Boosting, monotone | 44 | 1.986 | 0.526 | 1.461 | 0.05 | 19 |

## E6: model comparison (synthetic, 48 pooled participants)

**Verdict: No model is significantly better than ensemble; the simplest of the tied models is ridge.**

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

Each model vs the personal baseline:

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.357 | 0.0000 | 0.0000 | 0.288 | 0.426 |
| ridge | -0.241 | 0.0000 | 0.0000 | -0.310 | -0.171 |
| mixed_effects | 0.412 | 0.4124 | 0.4124 | 0.080 | 0.785 |
| random_forest | -0.243 | 0.0000 | 0.0000 | -0.306 | -0.185 |
| hgb_monotone | -0.141 | 0.0003 | 0.0006 | -0.211 | -0.073 |
| mlp | -0.266 | 0.0000 | 0.0000 | -0.319 | -0.212 |
| ensemble | -0.266 | 0.0000 | 0.0000 | -0.329 | -0.207 |

Post-hoc `mixed_effects_anchored`:

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | -0.248 | 0.0000 | 0.0000 | -0.314 | -0.181 |
| mixed_effects | mixed_effects_anchored | -0.661 | 0.0000 | 0.0000 | -0.993 | -0.363 |

Estimated fixed-effect coefficient on the personal baseline across the 48 folds: mean -0.66 (range -0.99 to -0.03); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored. Ensemble 90% coverage = 0.897 (flag threshold 0.88: not triggered).

## E7: does weighting help? (synthetic)

Main tier only; the sensitivity grid is in `results/synthetic/E7_summary.md`.

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.734 |  |  |  |  |  | 0.857 |  | 0.459 | reference |
| ewm_H7 | 2.786 | 0.052 | 0.031 | 0.075 | 0.0000 | 0.0001 | 0.851 | -0.006 | 0.450 | hurt |
| shrunk_k7 | 2.752 | 0.019 | 0.001 | 0.038 | 0.2345 | 0.2345 | 0.853 | -0.004 | 0.453 | no significant change |
| balanced | 2.733 | -0.001 | -0.001 | -0.000 | 0.0009 | 0.0017 | 0.857 | 0.000 | 0.460 | helped |
| poor_nights_lambda1 | 2.878 | 0.145 | 0.124 | 0.167 | 0.0000 | 0.0000 | 0.857 | -0.000 | 0.436 | hurt |
| poor_nights_lambda2 | 3.024 | 0.291 | 0.261 | 0.326 | 0.0000 | 0.0000 | 0.856 | -0.000 | 0.397 | hurt |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.833 |  |  |  |  |  | 0.843 |  | 0.424 | reference |
| ewm_H7 | 2.851 | 0.019 | -0.027 | 0.064 | 0.4124 | 1.0000 | 0.836 | -0.007 | 0.416 | no significant change |
| shrunk_k7 | 2.827 | -0.006 | -0.049 | 0.039 | 0.4124 | 1.0000 | 0.842 | -0.002 | 0.419 | no significant change |
| balanced | 2.824 | -0.008 | -0.020 | 0.003 | 0.5794 | 1.0000 | 0.844 | 0.001 | 0.426 | no significant change |
| poor_nights_lambda1 | 2.936 | 0.104 | 0.070 | 0.139 | 0.0000 | 0.0000 | 0.843 | -0.000 | 0.398 | hurt |
| poor_nights_lambda2 | 3.040 | 0.208 | 0.150 | 0.268 | 0.0000 | 0.0000 | 0.842 | -0.001 | 0.362 | hurt |

### ensemble

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.707 |  |  |  |  |  | 0.856 |  | 0.465 | reference |
| ewm_H7 | 2.748 | 0.041 | 0.019 | 0.062 | 0.0028 | 0.0085 | 0.851 | -0.005 | 0.457 | hurt |
| shrunk_k7 | 2.726 | 0.018 | -0.003 | 0.039 | 0.4242 | 0.8483 | 0.853 | -0.003 | 0.459 | no significant change |
| balanced | 2.707 | -0.000 | -0.002 | 0.002 | 0.8668 | 0.8668 | 0.855 | -0.000 | 0.465 | no significant change |
| poor_nights_lambda1 | 2.830 | 0.123 | 0.093 | 0.158 | 0.0000 | 0.0000 | 0.855 | -0.001 | 0.446 | hurt |
| poor_nights_lambda2 | 2.930 | 0.224 | 0.177 | 0.276 | 0.0000 | 0.0000 | 0.854 | -0.002 | 0.422 | hurt |

- Settings that significantly lowered MAE (main tier): ridge / balanced (-0.001, Holm p = 0.0017).
- Settings that significantly raised MAE (main tier): ridge / ewm_H7 (+0.052, Holm p = 0.0001); ridge / poor_nights_lambda1 (+0.145, Holm p = 0.0000); ridge / poor_nights_lambda2 (+0.291, Holm p = 0.0000); hgb_monotone / poor_nights_lambda1 (+0.104, Holm p = 0.0000); hgb_monotone / poor_nights_lambda2 (+0.208, Holm p = 0.0000); ensemble / ewm_H7 (+0.041, Holm p = 0.0085); ensemble / poor_nights_lambda1 (+0.123, Holm p = 0.0000); ensemble / poor_nights_lambda2 (+0.224, Holm p = 0.0000).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

---

## Files

- Per-experiment tables: `results/pmdata/` and `results/synthetic/` (E1 to E7 CSVs, `E6_summary.md`, `E7_summary.md`).
- Run info: `meta.json` (E1 to E5), `meta_E6_E7.json` (E6, E7); older versions as `meta_10fold_legacy.json`.
- Old 10-fold tables: `*_10fold_legacy.csv` (these include E3 and the 5-fold E5, which the new protocol replaced or left unchanged).

---

# Follow-up analyses (exploratory, PMData only)

**Exploratory follow-ups: not part of the pre-specified analysis plan.** They were added after the main results were known, so read them as hypothesis-generating. Full write-ups: `results/pmdata/E10_summary.md` and `results/pmdata/E9_summary.md`; code in `app/followups.py`, run with `scripts/run_followups.py`. E8 (person-specific sensitivity) was run last; no further analyses are planned. Write-up: `results/pmdata/E8_summary.md`, code in `app/person_sensitivity.py`.

## E10: calibrated power analysis

A synthetic study calibrated to PMData (16 people, about 102 days, PMData's stress and SE variability) with the stress effect set to 0, 0.25, 0.5, 1.0 and 1.5 SE points per stress level. For each, 20 simulated studies; ridge, leave-one-participant-out, within-person permutation test with 19 permutations. Power = share of studies with permutation p <= 0.05.

| true gain (SE pts per level) | studies detected (of 20) | power | 95% CI | mean ridge estimate |
|---|---|---|---|---|
| 0 | 2 | 0.10 | 0.03 to 0.30 | 0.01 |
| 0.25 | 15 | 0.75 | 0.53 to 0.89 | 0.27 |
| 0.5 | 20 | 1.00 | 0.84 to 1.00 | 0.54 |
| 1.0 | 20 | 1.00 | 0.84 to 1.00 | 1.08 |
| 1.5 | 20 | 1.00 | 0.84 to 1.00 | 1.64 |

The smallest effect detected in at least 80% of studies on this grid is 0.5 SE points per stress level (interpolated 80% point about 0.30). The 2 of 20 detections at effect 0 are consistent with the expected 1 in 20 (binomial p = 0.26 for two or more). The real PMData ridge estimate was 0.077 (p = 0.30), closest to the zero-effect row. So, if the model's assumptions hold (a linear effect, the same for everyone), an effect of about 0.5 SE points per stress level or more is unlikely in PMData, while an effect of 0.3 or smaller cannot be ruled out with 16 people. Only 20 simulations per row: the power values are rough.

## E9: both directions

The hour distribution of `effective_time_frame` (local time, Europe/Oslo) was checked first: 75% of the 1,747 stress reports are between 05:00 and 12:00 (median 09:10; busiest hour 09:00), 14% between 12:00 and 18:00 and 11% in the evening or night. On days with both a report and a night that ended that morning, the earliest report came after waking on 94.7% of days, and the latest report came before bedtime on 99.4% of days. Stress is mostly a morning report, so tonight's SE -> tomorrow's stress does not look into the future on most days; sensitivity runs keep only the days where the order demonstrably holds.

| direction | adds beyond the person's own history? (MAE diff, 95% CI, Holm p) | within-person slope (95% CI) |
|---|---|---|
| A: today's stress -> tonight's SE | no: +0.003 (-0.001 to +0.009), p = 0.65 | -0.10 SE points per stress level (-0.26 to +0.07) |
| B: tonight's SE -> tomorrow's stress | no: +0.002 (-0.004 to +0.010), p = 0.71 | -0.016 stress levels per SE point (-0.029 to -0.002) |

In neither direction does the other variable improve out-of-sample prediction beyond the person's own history (ties, so the simpler model is preferred). The sensitivity runs give the same picture (A before bedtime: +0.003; B after waking: -0.002, not significant). Only one descriptive number points anywhere: in direction B the in-sample within-person slope has a CI that excludes zero (nights with higher SE are followed by slightly lower stress), but it is tiny (10 SE points are about 0.16 stress levels) and does not help prediction. It is a weak hint, not a finding, and it does not say which variable drives the other.

## E8: person-specific stress sensitivity

For each of the 16 participants: the within-person slope of next-night SE on today's stress, a within-person permutation test (stress shuffled among the person's own days, 10,000 times), Benjamini-Hochberg across the 16 people, and a circular-shift robustness test that keeps day-to-day autocorrelation. Every participant's stress variation is reported because a person whose stress barely moves cannot show an effect.

**How much stress varies per person.** The within-person SD of stress ranges from 0.00 to 0.94 stress levels (median 0.64). Six of the 16 have SD < 0.5 (flagged as low stress variation): p12 (only 2 analysable days, constant stress 3), p02 (98% of days at one level), p03 (93%), p01 (88%), p11 (86%) and p13 (76%, but only 34 days). For these people the smallest slope that could be detected with 80% power is 1.3 to 7.1 SE points per stress level, far above any plausible effect; even for the better-varying people it is 0.7 to 1.8. With a typical effect of a few tenths of an SE point per level, no single person's data could confirm it.

**Result.** 0 of 16 participants are significant after BH (q >= 0.93 for everyone), with the shuffle test and with the circular-shift test, and also when restricted to the 10 people with adequate stress variation. Before correction no one reaches p < 0.05 (about 0.8 would be expected by chance). Direction: of the 15 people with a slope, 10 are negative (more stress, lower SE) and 5 positive (sign test p = 0.30); the average slope is about -0.13 SE points per stress level, in line with E9 and E5.

**Comparison with the mixed model.** The descriptive random-intercept + random-slope model finds essentially no between-person spread in slopes (random-slope SD 0.05, at the boundary). The spread of the per-person slopes (SD 0.38) is smaller than their typical standard error (0.91); the heterogeneity test is far from significant (Q = 6.9, p = 0.94). The E6 mixed model's fold-wise random-slope SD (0.22 on average) is not directly comparable but is also small. So there is no evidence of person-specific sensitivity in PMData, and also not enough data to rule out moderate differences.

Exploratory follow-up: not pre-declared, in-sample and descriptive; not causal.

---

# Data note: the PMData participant with an MAE of about 10 (E6)

**Who:** p12. Their personal-baseline MAE is 10.5 SE points; every other participant is between 1.7 and 3.1 (all E6 models give p12 an MAE of 6.5 to 10.5).

**Why:** p12 has almost no sleep data. Over about 4.5 months there are 83 stress reports but only **8 Fitbit sleep logs**, and only **2 labelled nights** (the other 15 participants have 34 to 144, median 96). Six of the 8 logs start between 08:00 and 18:00, that is daytime naps recorded as "main sleep"; only two are overnight. The two labelled nights are a 395-minute daytime nap (13:35 to 20:10, logged 24 Nov 2019, SE 98.7) and the one real night (601 minutes, 14 to 15 Feb 2020, SE 89.0). With no history, the first night is predicted from the training mean (87.4, error 11.4); for the second night the "personal baseline" is the nap's SE of 98.7 against an actual 89.0 (error 9.7). This is a data problem (daytime naps pass the 180-minute time-in-bed filter and count as nights; the device was barely worn at night), not a model problem. The same filter also lets through daytime-start logs for other participants (49 of 1,942 main sleeps in total, 30 of them p16's); nothing was changed, but it is worth a look before publication.

**Not removed.** p12 stays in every analysis, as pre-specified. Sensitivity line only (saved out-of-fold predictions, models not refitted, so p12's two nights were still in other folds' training data; `results/pmdata/E6_outlier_sensitivity.csv`):

| pooled MAE | personal baseline | ridge | random forest | MLP | ensemble | mixed effects |
|---|---|---|---|---|---|---|
| all 16 participants (1,473 nights) | 2.171 | 2.192 | 2.188 | 2.196 | 2.193 | 2.748 |
| without p12 (1,471 nights) | 2.159 | 2.182 | 2.178 | 2.186 | 2.183 | 2.743 |

p12 contributes 2 of 1,473 rows but about 0.01 SE points to every pooled MAE. All gaps to the personal baseline stay the same to within 0.007 (for example ridge +0.021 vs +0.022, mixed effects +0.577 vs +0.584), so no conclusion in this summary changes.

**Figure 1 note.** Figure 1 now shows each model's pooled MAE minus the personal baseline's pooled MAE (the same quantity as the E6 table, from saved out-of-fold predictions that reproduce the table exactly) with a 95% cluster bootstrap over participants. No model is below the baseline: differences are ridge +0.021 (0.002 to 0.041), MLP +0.025 (0.006 to 0.045), monotone boosting +0.097 (0.037 to 0.161), random forest +0.017 (-0.020 to 0.054), ensemble +0.022 (-0.009 to 0.054), post-hoc anchored mixed effects +0.009 (-0.001 to 0.018). This weights participants by their number of nights, unlike the per-participant Wilcoxon tests of E6 (which remain the pre-specified verdict); both say the same thing: nothing beats the personal baseline. The previous version is kept as `fig1_legacy_per_participant`.


---

# Data-definition correction: what counts as a night (PMData)

**What was wrong.** The loader treated every Fitbit sleep log marked "main sleep" with at least 180 minutes in bed as a night. Some of those logs are daytime sleeps, and one of them can even displace the real night recorded for the same date (the loader keeps the longest log per date). The effect showed up as the participant with an MAE of about 10 (p12: a 395-minute afternoon nap counted as a night).

**The correction (a data-definition fix, decided before any new result was seen).** A sleep log counts as a night only if its local start time is between 18:00 and 06:00 (18:00 up to, but not including, 06:00; a log without a start time cannot be shown to be a night and is not one). Nothing else in the loader, the features, the models or the evaluation protocol was changed; the stress-report timing check in E9 uses the same night definition. The earlier behaviour remains available with `S2S_PMDATA_NIGHT_FILTER=false` (config flag `PMDATA_NIGHT_FILTER`). The loader logs, for every participant, how many logs were dropped, and the counts are saved in `results/pmdata/night_filter_log.csv`. Tests: `tests/test_pmdata_loader.py`.

**What it changed in the data.** Of 1,918 eligible logs (main sleep, at least 180 minutes in bed), 98 (5.1%) are dropped, and labelled nights fall from 1,473 to 1,414. Fourteen participants lose 0 to 4 logs; the two exceptions are:
- **p12** (almost no night data): 4 of 5 eligible logs dropped; 1 labelled night remains (SE 89.0, the one real overnight sleep). Its MAE of about 10 is gone.
- **p16**: 85 of 151 eligible logs dropped, and labelled nights fall from 81 to 29. These are not naps: they are sleeps of about 7.5 hours that start between 06:00 and 10:00, mostly in December to February (in November and March most of p16's sleeps start at night), which looks like a changed or shift-work schedule. Under the 18:00 to 06:00 rule they are not nights. This is a consequence of the rule as defined, not a fault in the code, but it means p16 now contributes far fewer nights than before.

**Before/after (PMData, everything else unchanged).** "Before" is `results/pmdata_before_night_filter/`, "after" is `results/pmdata/`. The pooled-MAE brackets are the difference to the personal baseline.

| quantity | before | after |
|---|---|---|
| Data: labelled nights (16 participants) | 1473 | 1414 |
| Data: mean SE / share of nights with SE < 85 | 87.37 / 21.0% | 87.39 / 21.1% |
| E1 MAE: population mean | 2.674 | 2.698 |
| E1 MAE: personal baseline | 2.171 | 2.171 |
| E1 MAE: ridge | 2.192 | 2.192 |
| E1 MAE: monotone boosting | 2.268 | 2.257 |
| E5 stress-effect estimate / permutation p: Ridge | 0.077 / 0.30 | -0.017 / 0.55 |
| E5 stress-effect estimate / permutation p: Boosting, monotone | 0.497 / 0.75 | 0.435 / 0.75 |
| E6 pooled MAE: personal_baseline | 2.171 | 2.171 |
| E6 pooled MAE: ridge | 2.192 (+0.021) | 2.192 (+0.021) |
| E6 pooled MAE: random_forest | 2.188 (+0.017) | 2.193 (+0.023) |
| E6 pooled MAE: mlp | 2.196 (+0.025) | 2.229 (+0.059) |
| E6 pooled MAE: hgb_monotone | 2.268 (+0.097) | 2.257 (+0.086) |
| E6 pooled MAE: ensemble | 2.193 (+0.022) | 2.205 (+0.034) |
| E6 pooled MAE: mixed_effects | 2.748 (+0.577) | 2.510 (+0.340) |
| E6 pooled MAE: mixed_effects_anchored (post-hoc) | 2.180 (+0.009) | 2.181 (+0.011) |
| E6 pooled MAE: last_night | 2.844 (+0.673) | 2.844 (+0.673) |
| E6 verdict | No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline. | No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline. |
| E6 Friedman p | 0.0000 | 0.0000 |
| E6 models significantly better / worse than the baseline (Holm p < 0.05) | 0 / 1 | 0 / 3 |
| E7 main-tier settings that significantly lowered / raised MAE | 0 / 8 | 0 / 4 |
| E8 participants with a slope / significant after BH (shuffle, circular) | 15 / 0, 0 | 15 / 0, 0 |
| E8 negative / positive slopes; mean slope (SE pts per stress level) | 10 / 5; -0.107 | 9 / 6; -0.041 |
| E9 report after waking (share of days) | 94.7% | 94.9% |
| E9 A: stress -> next-night SE: MAE diff vs history only (Holm p) | +0.003 (p = 0.65) | +0.002 (p = 0.46) |
| E9 A: stress -> next-night SE: within-person slope (95% CI) | -0.098 (-0.258 to +0.069) | -0.069 (-0.220 to +0.098) |
| E9 B: night's SE -> next-day stress: MAE diff vs history only (Holm p) | +0.002 (p = 0.71) | -0.002 (p = 0.35) |
| E9 B: night's SE -> next-day stress: within-person slope (95% CI) | -0.016 (-0.029 to -0.002) | -0.015 (-0.028 to -0.001) |
| E10 power at true effect 0 | 2/20 = 0.10 | 2/20 = 0.10 |
| E10 power at true effect 0.25 | 15/20 = 0.75 | 14/20 = 0.70 |
| E10 power at true effect 0.5 | 20/20 = 1.00 | 20/20 = 1.00 |
| E10 smallest effect with >= 80% power (grid) | 0.50 | 0.50 |
| SHAP top 3 features: random forest | Personal SE baseline (0.22); Stress z-score (own history) (0.13); Stress vs own past average (0.13) | Personal SE baseline (0.20); Stress z-score (own history) (0.14); Stress vs own past average (0.12) |
| SHAP top 3 features: ridge | Stress change vs yesterday (0.23); Personal SE baseline (0.22); Stress yesterday (0.12) | Stress change vs yesterday (0.22); Personal SE baseline (0.19); Stress vs own past average (0.13) |

**What did not change.** The conclusions are the same. The E6 verdict is identical: no model is significantly better than the personal baseline (pooled MAE 2.171 in both versions). The stress-effect permutation test is still null (ridge estimate +0.077 before, -0.017 after; p = 0.30 and 0.55). Weighting still never helps (no setting lowers MAE; four poor-night settings significantly raise it, eight before). E8 still finds no significant person-specific slope after Benjamini-Hochberg, E9 still finds no predictive gain in either direction (the within-person slope for tonight's SE to tomorrow's stress still has a CI excluding zero, but is tiny), E10 still puts the smallest effect detected with at least 80% power at 0.5 SE points per stress level (0.25: 15 of 20 before, 14 of 20 after), and SHAP still ranks the personal baseline first for the random forest and gives the same three top features.

**What did change.** The pre-specified `mixed_effects` model improves (pooled MAE 2.748 to 2.510) because the p12 outlier no longer counts as a night, but it is still clearly worse than the baseline (Holm p = 0.038, was 0.27). With less noisy data the MLP is now also significantly worse than the baseline (+0.062 per participant, Holm p = 0.025) and the ensemble is a little further behind (+0.034 vs +0.022 pooled); so three models (last night's SE, mixed effects, MLP) are significantly worse than the baseline instead of one. Ridge, random forest and monotone boosting keep their ranks, within a few hundredths of an SE point. The previous p12 note above (MAE of about 10) describes the pre-correction data; with the correction p12 is a participant with one labelled night and its exclusion changes no pooled MAE (`E6_outlier_sensitivity.csv`).

**Caveats.** The correction is only as good as the 18:00 to 06:00 rule: it removes daytime naps but also real sleeps that start after 06:00 (p16), so shift-work-like schedules are not covered by this definition. Sixteen participants remain a small sample, and every comparison keeps the "tie" reading described earlier.

**Sensitivity to the night window (exploratory, report only).** Re-running only E5 and E6 with the window widened to 18:00-10:00 (so morning sleeps like p16's count and afternoon naps still do not; 9 of 1,918 eligible logs dropped, 1,469 labelled nights; `results/pmdata_sensitivity_window_10/`) gives the same verdict: no model is significantly better than the personal baseline. Pooled MAE, 18:00-06:00 to 18:00-10:00: personal baseline 2.171 to 2.159, ridge 2.192 to 2.178, random forest 2.193 to 2.178, ensemble 2.205 to 2.173, mixed effects 2.510 to 2.468; the ridge stress-effect estimate is +0.076 (permutation p = 0.45; 18:00-06:00: -0.017, p = 0.55). Only the margin moves: the MLP is no longer significantly worse than the baseline (Holm p 0.025 to 0.086) and monotone boosting now is (0.052 to 0.025). The primary rule stays 18:00-06:00.

---

# Timing audit (E11) and equivalence test (E12)

New analyses, **pre-specified in `NEXT_STEPS.md` before any number was seen**, run on the night-filtered PMData (18:00-06:00 rule) with leave-one-participant-out folds. Files: `results/pmdata/E11_*` and `E12_*`, figure `fig9_e11_timing_audit`. Associations in these data, not causal effects.

**E11, H1 verdict (the pre-specified rule): H1 not supported: no later alignment is significantly better than the strict one (a tie).**

The question: do wellness inputs reported the morning after a night make that night look more predictable than inputs reported the day before it? The same night is predicted under three alignments, scored on identical rows: **891 nights from 15 participants** (nights where the outcome and all three input sets exist; p12 drops out). A = day e-1 items (strict), B = day e items (after waking; sleep quality and sleep duration are not used), C = days e-3 to e plus the previous night's SE; all also get the personal baseline. B and C use information from after the night, so they are audit models, never forecasts.

| ridge, same 891 nights | pooled MAE | mean per-participant MAE |
|---|---|---|
| personal baseline (no wellness inputs) | 1.998 | 1.951 |
| A strict (day before) | 2.001 | 1.965 |
| B morning-after (day of) | 1.994 | 1.936 |
| C base-paper style | 2.005 | 1.969 |

Primary test (ridge, paired Wilcoxon over participants, Holm over 2): **B vs A -0.029 SE points** (95% CI -0.075 to +0.010, Holm p = 0.214); **C vs A +0.003** (CI -0.028 to +0.036, Holm p = 0.934). So morning-after inputs are nominally a little better than strict ones, but not distinguishably so, and the base-paper-style alignment is no better than strict. None of the ridge alignments differs from the personal baseline alone (Holm p >= 0.69).

Secondary, not part of the verdict: the random forest with strict inputs (A) is significantly worse than the personal baseline (+0.042, Holm p = 0.025), while with B or C it is level with it; C vs A for the random forest is -0.051 (CI -0.089 to -0.019, Holm p = 0.021) and B vs A -0.051 (Holm p = 0.073). That fits a flexible model that benefits when it is given inputs closer to the night, but it is a secondary result on 15 people and does not change the pre-specified verdict. Out-of-fold permutation importance under B: **fatigue** is the only item the models clearly rely on (MAE increase 0.014 for ridge and for the random forest), stress follows (0.007 and 0.004), mood, readiness and soreness add nothing.

**E12, equivalence of the ridge stress effect (TOST, bounds +-0.5 SE points per stress level).** The estimate is the E5 quantity: **-0.017** SE points per stress level (it is identical to the E5 value), participant-cluster bootstrap 90% CI **-0.074 to +0.053**. Both one-sided p-values are 0.0005 (the smallest value 2,000 resamples can give), TOST p = 0.0005, so **equivalence within +-0.5 SE points per stress level is concluded**: the stress effect estimated by the strict-alignment ridge is negligible relative to what this design could detect. Caveats: the bootstrap resamples participants but does not refit the out-of-fold models, the +-0.5 bound is the design sensitivity found in E10 (not a clinical threshold), and the estimate describes the model, not a causal effect of stress on sleep.

**Post-hoc robustness check, not pre-specified: refit cluster bootstrap and permutation-null cross-check (E12).** The TOST interval above keeps the out-of-fold models fixed and is too narrow. Re-fitting ridge on each of 500 participant resamples (leave-one-participant-out re-run on every resample; all copies of a participant drawn more than once are held out together in the same fold, so no person is ever in both training and test) gives a 90% CI of **-0.240 to +0.267 SE points per stress level** (width 0.51 against 0.13 before; bootstrap SD 0.16), which **still lies inside +-0.5** (one-sided bootstrap p = 0.004 and 0.006, TOST p = 0.006). The permutation-null cross-check used for E14, run here with 199 permutations for E12, gives a null SD of 0.166, i.e. an interval of -0.29 to +0.26 (estimate +-1.645 SD), also inside +-0.5. The conclusion (equivalence within +-0.5) stands, with an interval about four times wider than the pre-specified one. Files: `results/posthoc_refit_bootstrap/` (the pre-specified E12 files are unchanged).

---

# MMASH sanity check (E13)

**Exploratory, between-person; pre-specified in `NEXT_STEPS.md` before any MMASH analysis was run.** One night per participant in an independent dataset (MMASH, healthy adults monitored for 24 hours); it checks the direction of the stress-sleep association between people, not the within-person effect studied in PMData, and not forecasting. Associations, not causal effects. Files: `results/mmash/E13_*`, figure `fig10_e13_mmash_scatter`.

**Verdict (pre-specified rule: one-sided Spearman p < 0.05 with rho < 0): H1 not supported.** The Daily Stress Inventory score and actigraphic sleep efficiency are not negatively correlated: **rho = +0.06 (95% bootstrap CI -0.35 to +0.46), n = 21, one-sided p = 0.61 (two-sided p = 0.79).** (22 users; user_11 has no night in `sleep.csv` and is excluded.)

Secondary, one Holm family of 4, reported and not part of the verdict (two-sided Spearman against sleep efficiency):

| measure | n | rho | 95% CI | Holm p |
|---|---|---|---|---|
| STAI state anxiety | 21 | +0.53 | +0.06 to +0.85 | 0.056 |
| STAI trait anxiety | 20 | +0.04 | -0.46 to +0.51 | 0.870 |
| Before-sleep cortisol | 20 | +0.29 | -0.22 to +0.70 | 0.621 |
| Daytime HRV (median 5-min RMSSD) | 21 | +0.21 | -0.33 to +0.63 | 0.726 |

None survives Holm correction. The one nominal signal, state anxiety, goes the opposite way to the expected direction (higher state anxiety with higher sleep efficiency; raw p = 0.014, Holm p = 0.056), so it is not support for the hypothesis; with 21 people it is better read as noise.

**Minimum detectable correlation.** With n = 22, a Spearman correlation has to reach about **|rho| = 0.55** to be detected with 80% power by the one-sided primary test (0.60 for a two-sided test; 0.56 and 0.62 with the 21 people available). So only large between-person associations could have been found; the null result does not rule out moderate ones.

**Rules used (all fixed in advance):** only measures taken before the sleep (the Daily Stress Inventory and STAI from the questionnaire, the "before sleep" saliva sample, RR intervals before the in-bed time; never the "wake up" sample, the morning PANAS or Actigraph/Activity files); sleep efficiency = total sleep time / minutes in bed pooled over the in-bed periods starting 18:00-06:00; STAI values outside 20-80 (user_7's trait score of 0) treated as missing; HRV = median of 5-minute RMSSD segments before bedtime with standard artifact rules. Caveat: `questionnaire.csv` has no timestamp, so "before the sleep" for the questionnaires rests on the dataset's design. The folder path in the request was a placeholder; the data found at `C:\Users\rkred\Downloads\mmash-1.0.0\...\DataPaper` was used.

---

# E14 LifeSnaps replication

**Pre-specified (rules in `NEXT_STEPS.md`, section "E14 (approved)", written before any LifeSnaps model was run; the TOST bound was set by a power simulation run first).** An independent dataset with self-reported tension (SEMA) and Fitbit sleep, same leakage-safe design as E5/E6/E12: personal baseline vs ridge and random forest, leave-one-participant-out, within-person permutation test, TOST. Files: `results/lifesnaps/E14_*`, data copies in `data/raw/lifesnaps/`. Associations, not causal effects.

**Verdict (pre-specified rule): H1 not supported.** Adding the previous day's tension share (SEMA TENSE/ANXIOUS answers made 09:00-20:59) to the personal baseline does not improve the forecast of the night's sleep efficiency: **ridge minus baseline = +0.016 SE points per participant (95% CI -0.002 to +0.036; paired Wilcoxon p = 0.26)**, i.e. a tie, and the simpler baseline is preferred. Pooled MAE: baseline 2.235, ridge 2.252, random forest 2.268.

| (primary analysis set: 31 participants, 1,447 nights) | result |
|---|---|
| Random forest vs baseline (Wilcoxon) | +0.029 (CI +0.001 to +0.062), raw p = 0.17, Holm p = 0.34 |
| Within-person permutation test of the ridge effect (199 permutations, one-sided) | effect +0.032 SE points (tension share 0 vs 1), raw and Holm p = 0.46 (null mean +0.027, SD 0.27) |
| TOST, bound +-0.80 SE points (from the power simulation), 90% CI | estimate +0.032, CI +0.017 to +0.048, both one-sided p = 0.0005: **equivalence concluded** |

**The TOST bound is 0.80 SE points (tension share 0 vs 1), not PMData's 0.5.** It is the effect detected with 80% power in the pre-run simulation (40 simulated studies per effect size, 99 permutations, calibrated on marginal distributions only): power 0.03 at no effect, 0.53 at 0.5 SE points and 1.00 from 1 SE point up; the interpolated 80% point is 0.789, rounded up to 0.80 (the grid is coarse between 0.5 and 1, so the value is approximate). **Caution on the TOST:** the cluster bootstrap keeps the out-of-fold models fixed, so its CI (0.03 wide) understates the uncertainty (the same limitation applies to E12); a rough post-hoc cross-check using the spread of the permutation null (SD 0.27) gives -0.41 to +0.47, which also lies inside +-0.80. The ridge estimate is on a binary-share scale, so it is not comparable with PMData's per-level effect.

**Selection (participants / nights remaining):** all daily rows 71 / 7,410; with a sleep record 69 / 3,551; time in bed 180-960 minutes and minutesAsleep > 0: 65 / 3,452 (99 nights lost); plus a tension share on day D-1: 53 / 1,670; participants with >= 20 eligible nights (primary): 31 / 1,447 (22 participants, 223 nights lost); >= 10 nights (sensitivity): 44 / 1,637. De-duplicating the hourly file removed 70 extra rows (69 identical, none containing a SEMA answer), so no tension value changed.

**Sensitivity analyses (not part of the verdict):** all agree. Analysis set >= 10 nights (44 participants): ridge minus baseline +0.012 (p = 0.47), effect +0.020. Any-tense answer (max) as input: +0.014 (p = 0.25), effect +0.055. Same-day answers (labelled an audit: with the evidence that row D is the night ending on D, they follow the night): +0.010 (p = 0.85), effect +0.019. Fitbit's own `sleep_efficiency` as outcome (a different, undocumented quantity with a larger spread): -0.016 (p = 0.58), effect -0.55 SE points, which is the opposite sign and small relative to that column's within-person spread; the +-0.80 bound was derived for the computed SE and is not rescaled for this column.

**Limitations (as pre-stated):** without start times the 18:00-06:00 night rule cannot be applied, so long daytime sleeps inside the 180-960 minute window cannot be detected; tension is a binary flag aggregated to a share of 1-3 answers a day; many days are missing and participants are very unbalanced; the power simulation does not simulate missing days, so the bound is somewhat optimistic. Taken together with PMData, the replication gives the same answer: the previous day's reported stress does not improve the forecast beyond the person's own baseline, and the estimated effect is negligible at the stated bounds.

**Post-hoc robustness check, not pre-specified: refit cluster bootstrap (E14).** The pre-specified TOST interval (+0.017 to +0.048) keeps the out-of-fold models fixed and is far too narrow. Re-fitting ridge on each of 500 participant resamples (leave-one-participant-out re-run on every resample; all copies of a participant drawn more than once are held out together in the same fold, so no person is ever in both training and test) gives a 90% CI of **-0.320 to +0.388 SE points** (tension share 0 vs 1; width 0.71 against 0.03, about 23 times wider; bootstrap SD 0.22), which **still lies inside +-0.80** (one-sided bootstrap p = 0.002 for both bounds, TOST p = 0.002). The permutation-null cross-check above (null SD 0.27, interval -0.41 to +0.47) agrees. The conclusion (equivalence within +-0.80 SE points) stands, with the interval ends at about 40% and 49% of the bound. Files: `results/posthoc_refit_bootstrap/` (the pre-specified E14 files are unchanged).
