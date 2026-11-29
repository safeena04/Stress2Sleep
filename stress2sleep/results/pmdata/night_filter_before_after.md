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
