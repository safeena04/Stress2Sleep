# E7: does weighting help? (synthetic)

Models: ridge, hgb_monotone, ensemble (ridge and hgb_monotone, plus the best learner from E6: ensemble). Each setting is compared with the same model's unweighted default (expanding personal baseline, no sample weights) on identical participant-held-out folds; 48 held-out participants (3 dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.

How to read this. **Main** = the pre-declared settings (half-life H = 7 days, shrinkage k = 7, balanced weights, poor-night lambda in [1.0, 2.0]). **Sensitivity** = the other H / k values; they show how fragile the result is and are *not* pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over participants).

## Main result (pre-declared settings)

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

## Sensitivity grid

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.734 |  |  |  |  |  | 0.857 |  | 0.459 | reference |
| ewm_H3 | 2.823 | 0.089 | 0.056 | 0.126 | 0.0000 | 0.0000 | 0.844 | -0.012 | 0.437 | hurt |
| ewm_H14 | 2.761 | 0.027 | 0.012 | 0.042 | 0.0016 | 0.0062 | 0.854 | -0.002 | 0.457 | hurt |
| ewm_H30 | 2.742 | 0.008 | -0.000 | 0.018 | 0.1260 | 0.2520 | 0.856 | -0.001 | 0.460 | no significant change |
| shrunk_k3 | 2.735 | 0.002 | -0.008 | 0.012 | 0.7411 | 0.7411 | 0.855 | -0.001 | 0.459 | no significant change |
| shrunk_k14 | 2.776 | 0.042 | 0.015 | 0.072 | 0.0187 | 0.0560 | 0.850 | -0.007 | 0.444 | no significant change |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.833 |  |  |  |  |  | 0.843 |  | 0.424 | reference |
| ewm_H3 | 2.882 | 0.050 | -0.003 | 0.101 | 0.1479 | 0.5914 | 0.823 | -0.020 | 0.398 | no significant change |
| ewm_H14 | 2.811 | -0.022 | -0.065 | 0.017 | 0.5249 | 0.9461 | 0.844 | 0.001 | 0.430 | no significant change |
| ewm_H30 | 2.807 | -0.026 | -0.062 | 0.009 | 0.2148 | 0.6444 | 0.844 | 0.000 | 0.431 | no significant change |
| shrunk_k3 | 2.800 | -0.032 | -0.069 | 0.006 | 0.1000 | 0.5002 | 0.844 | 0.001 | 0.426 | no significant change |
| shrunk_k14 | 2.877 | 0.045 | -0.014 | 0.115 | 0.4731 | 0.9461 | 0.836 | -0.007 | 0.398 | no significant change |

### ensemble

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.707 |  |  |  |  |  | 0.856 |  | 0.465 | reference |
| ewm_H3 | 2.784 | 0.076 | 0.043 | 0.107 | 0.0001 | 0.0003 | 0.844 | -0.012 | 0.444 | hurt |
| ewm_H14 | 2.726 | 0.018 | -0.001 | 0.035 | 0.0390 | 0.1558 | 0.854 | -0.002 | 0.464 | no significant change |
| ewm_H30 | 2.709 | 0.002 | -0.010 | 0.013 | 0.5794 | 1.0000 | 0.855 | -0.000 | 0.466 | no significant change |
| shrunk_k3 | 2.707 | -0.000 | -0.012 | 0.012 | 0.5655 | 1.0000 | 0.855 | -0.001 | 0.465 | no significant change |
| shrunk_k14 | 2.757 | 0.049 | 0.016 | 0.084 | 0.0501 | 0.1558 | 0.849 | -0.006 | 0.448 | no significant change |

## In plain words

- Settings that significantly lowered MAE (main tier): ridge / balanced (-0.001, Holm p = 0.0017).
- Settings that significantly raised MAE (main tier): ridge / ewm_H7 (+0.052, Holm p = 0.0001); ridge / poor_nights_lambda1 (+0.145, Holm p = 0.0000); ridge / poor_nights_lambda2 (+0.291, Holm p = 0.0000); hgb_monotone / poor_nights_lambda1 (+0.104, Holm p = 0.0000); hgb_monotone / poor_nights_lambda2 (+0.208, Holm p = 0.0000); ensemble / ewm_H7 (+0.041, Holm p = 0.0085); ensemble / poor_nights_lambda1 (+0.123, Holm p = 0.0000); ensemble / poor_nights_lambda2 (+0.224, Holm p = 0.0000).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

## Limitations and notes

- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than the main setting, that is a hypothesis for new data, not a finding.
- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; coverage is therefore not reported.
- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night weights) are not tested.
- What-if curves and importances describe the model, not a causal effect of stress on sleep.
- Synthetic runs pool the held-out participants of all seeds as independent units.
