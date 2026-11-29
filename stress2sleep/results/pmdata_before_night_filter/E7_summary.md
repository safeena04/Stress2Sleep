# E7: does weighting help? (pmdata)

Models: ridge, hgb_monotone, random_forest (ridge and hgb_monotone, plus the best learner from E6: random_forest). Each setting is compared with the same model's unweighted default (expanding personal baseline, no sample weights) on identical participant-held-out folds; 16 held-out participants (1 dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.

How to read this. **Main** = the pre-declared settings (half-life H = 7 days, shrinkage k = 7, balanced weights, poor-night lambda in [1.0, 2.0]). **Sensitivity** = the other H / k values; they show how fragile the result is and are *not* pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over participants).

## Main result (pre-declared settings)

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

## Sensitivity grid

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.192 |  |  |  |  |  | 0.772 |  | 0.251 | reference |
| ewm_H3 | 2.237 | -0.002 | -0.129 | 0.071 | 0.0654 | 0.2616 | 0.776 | 0.005 | 0.233 | no significant change |
| ewm_H14 | 2.188 | 0.002 | -0.028 | 0.037 | 0.8603 | 1.0000 | 0.784 | 0.013 | 0.259 | no significant change |
| ewm_H30 | 2.185 | 0.001 | -0.017 | 0.024 | 0.7436 | 1.0000 | 0.781 | 0.010 | 0.258 | no significant change |
| shrunk_k3 | 2.173 | -0.241 | -0.705 | -0.002 | 0.0335 | 0.1677 | 0.772 | 0.000 | 0.264 | no significant change |
| shrunk_k14 | 2.196 | -0.240 | -0.752 | 0.039 | 0.2114 | 0.6343 | 0.767 | -0.005 | 0.250 | no significant change |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.268 |  |  |  |  |  | 0.746 |  | 0.209 | reference |
| ewm_H3 | 2.330 | 0.045 | -0.033 | 0.120 | 0.3225 | 1.0000 | 0.753 | 0.007 | 0.180 | no significant change |
| ewm_H14 | 2.256 | 0.012 | -0.049 | 0.075 | 0.8603 | 1.0000 | 0.768 | 0.022 | 0.213 | no significant change |
| ewm_H30 | 2.264 | 0.010 | -0.039 | 0.065 | 0.9399 | 1.0000 | 0.759 | 0.013 | 0.210 | no significant change |
| shrunk_k3 | 2.239 | -0.237 | -0.706 | 0.014 | 0.2744 | 1.0000 | 0.757 | 0.011 | 0.221 | no significant change |
| shrunk_k14 | 2.318 | -0.178 | -0.694 | 0.116 | 0.5966 | 1.0000 | 0.758 | 0.012 | 0.181 | no significant change |

### random_forest

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.188 |  |  |  |  |  | 0.778 |  | 0.256 | reference |
| ewm_H3 | 2.250 | 0.052 | 0.002 | 0.107 | 0.0739 | 0.3696 | 0.776 | -0.002 | 0.217 | no significant change |
| ewm_H14 | 2.194 | 0.028 | -0.010 | 0.070 | 0.3755 | 1.0000 | 0.787 | 0.009 | 0.259 | no significant change |
| ewm_H30 | 2.197 | 0.019 | -0.004 | 0.046 | 0.2522 | 1.0000 | 0.783 | 0.005 | 0.256 | no significant change |
| shrunk_k3 | 2.183 | -0.217 | -0.677 | 0.022 | 0.7436 | 1.0000 | 0.777 | -0.001 | 0.261 | no significant change |
| shrunk_k14 | 2.207 | -0.206 | -0.694 | 0.055 | 0.7436 | 1.0000 | 0.774 | -0.004 | 0.250 | no significant change |

## In plain words

- Settings that significantly lowered MAE (main tier): none.
- Settings that significantly raised MAE (main tier): ridge / poor_nights_lambda1 (+0.127, Holm p = 0.0023); ridge / poor_nights_lambda2 (+0.259, Holm p = 0.0008); hgb_monotone / balanced (+0.181, Holm p = 0.0084); hgb_monotone / poor_nights_lambda1 (+0.151, Holm p = 0.0107); hgb_monotone / poor_nights_lambda2 (+0.276, Holm p = 0.0107); random_forest / balanced (+0.111, Holm p = 0.0064); random_forest / poor_nights_lambda1 (+0.096, Holm p = 0.0040); random_forest / poor_nights_lambda2 (+0.192, Holm p = 0.0021).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

## Limitations and notes

- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than the main setting, that is a hypothesis for new data, not a finding.
- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; coverage is therefore not reported.
- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night weights) are not tested.
- What-if curves and importances describe the model, not a causal effect of stress on sleep.
