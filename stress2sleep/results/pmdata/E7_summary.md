# E7: does weighting help? (pmdata)

Models: ridge, hgb_monotone (ridge and hgb_monotone, plus the best learner from E6: ridge). Each setting is compared with the same model's unweighted default (expanding personal baseline, no sample weights) on identical participant-held-out folds; 16 held-out participants (1 dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.

How to read this. **Main** = the pre-declared settings (half-life H = 7 days, shrinkage k = 7, balanced weights, poor-night lambda in [1.0, 2.0]). **Sensitivity** = the other H / k values; they show how fragile the result is and are *not* pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over participants).

## Main result (pre-declared settings)

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.192 |  |  |  |  |  | 0.776 |  | 0.261 | reference |
| ewm_H7 | 2.198 | 0.016 | -0.014 | 0.049 | 0.3755 | 0.7509 | 0.790 | 0.014 | 0.267 | no significant change |
| shrunk_k7 | 2.191 | -0.013 | -0.046 | 0.022 | 0.2114 | 0.6343 | 0.777 | 0.001 | 0.263 | no significant change |
| balanced | 2.184 | -0.002 | -0.014 | 0.010 | 0.5966 | 0.7509 | 0.776 | 0.000 | 0.263 | no significant change |
| poor_nights_lambda1 | 2.299 | 0.136 | 0.076 | 0.213 | 0.0002 | 0.0009 | 0.772 | -0.004 | 0.224 | hurt |
| poor_nights_lambda2 | 2.436 | 0.290 | 0.191 | 0.412 | 0.0001 | 0.0005 | 0.769 | -0.007 | 0.161 | hurt |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.257 |  |  |  |  |  | 0.748 |  | 0.214 | reference |
| ewm_H7 | 2.265 | -0.031 | -0.139 | 0.045 | 0.7820 | 1.0000 | 0.770 | 0.022 | 0.219 | no significant change |
| shrunk_k7 | 2.285 | 0.012 | -0.056 | 0.090 | 0.9399 | 1.0000 | 0.760 | 0.012 | 0.206 | no significant change |
| balanced | 2.292 | -0.003 | -0.103 | 0.064 | 0.4332 | 1.0000 | 0.734 | -0.014 | 0.192 | no significant change |
| poor_nights_lambda1 | 2.393 | 0.212 | 0.105 | 0.342 | 0.0008 | 0.0031 | 0.735 | -0.013 | 0.158 | hurt |
| poor_nights_lambda2 | 2.525 | 0.353 | 0.217 | 0.500 | 0.0004 | 0.0021 | 0.726 | -0.022 | 0.082 | hurt |

## Sensitivity grid

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.192 |  |  |  |  |  | 0.776 |  | 0.261 | reference |
| ewm_H3 | 2.236 | 0.043 | 0.009 | 0.075 | 0.0443 | 0.2216 | 0.784 | 0.008 | 0.244 | no significant change |
| ewm_H14 | 2.188 | 0.008 | -0.020 | 0.043 | 0.8999 | 1.0000 | 0.789 | 0.013 | 0.270 | no significant change |
| ewm_H30 | 2.185 | 0.000 | -0.020 | 0.025 | 0.8209 | 1.0000 | 0.786 | 0.010 | 0.268 | no significant change |
| shrunk_k3 | 2.182 | -0.018 | -0.041 | 0.006 | 0.0739 | 0.2957 | 0.777 | 0.000 | 0.269 | no significant change |
| shrunk_k14 | 2.207 | -0.001 | -0.044 | 0.051 | 0.6322 | 1.0000 | 0.773 | -0.003 | 0.254 | no significant change |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.257 |  |  |  |  |  | 0.748 |  | 0.214 | reference |
| ewm_H3 | 2.317 | 0.079 | 0.006 | 0.148 | 0.0335 | 0.1677 | 0.766 | 0.018 | 0.190 | no significant change |
| ewm_H14 | 2.242 | 0.008 | -0.074 | 0.093 | 1.0000 | 1.0000 | 0.778 | 0.030 | 0.239 | no significant change |
| ewm_H30 | 2.254 | 0.022 | -0.023 | 0.074 | 0.5619 | 1.0000 | 0.764 | 0.016 | 0.226 | no significant change |
| shrunk_k3 | 2.264 | -0.017 | -0.100 | 0.058 | 0.9799 | 1.0000 | 0.754 | 0.006 | 0.220 | no significant change |
| shrunk_k14 | 2.337 | 0.075 | -0.020 | 0.170 | 0.3225 | 1.0000 | 0.761 | 0.013 | 0.178 | no significant change |

## In plain words

- Settings that significantly lowered MAE (main tier): none.
- Settings that significantly raised MAE (main tier): ridge / poor_nights_lambda1 (+0.136, Holm p = 0.0009); ridge / poor_nights_lambda2 (+0.290, Holm p = 0.0005); hgb_monotone / poor_nights_lambda1 (+0.212, Holm p = 0.0031); hgb_monotone / poor_nights_lambda2 (+0.353, Holm p = 0.0021).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

## Limitations and notes

- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than the main setting, that is a hypothesis for new data, not a finding.
- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; coverage is therefore not reported.
- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night weights) are not tested.
- What-if curves and importances describe the model, not a causal effect of stress on sleep.
