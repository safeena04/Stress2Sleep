# E8: person-specific stress sensitivity (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).** Descriptive and in-sample (nothing is predicted, so there is no train/test split). It describes associations in these data, not a causal effect of stress on sleep.

## Design

- For each participant, the within-person OLS slope of next-night SE on today's stress (SE points per stress level; negative = more stress goes with lower SE, the expected direction). Days with both values only.
- **Within-person permutation test** (primary, as specified): the person's stress values are shuffled among their own days 10,000 times; two-sided p. **Circular-shift test** (robustness): the stress series is rotated along the calendar (every non-zero shift, exact), which keeps the day-to-day autocorrelation of both series; a plain shuffle ignores that and can be too optimistic when both series drift slowly.
- **Benjamini-Hochberg** across the 16 participants (false-discovery rate 0.05), separately for each test. A BH q below 0.05 is called significant.
- **Stress variation:** the person's SD of stress on the analysed days, the number of levels used and the share of days on the most common level. Participants with SD < 0.5 stress levels are flagged 'low stress variation' (a descriptive threshold fixed before looking at the slopes).
- **Minimum detectable slope:** 2.8 x the slope's standard error (about 80% power at the 5% level, assuming independent errors, so it is optimistic when nights are autocorrelated). Compare it with plausible effects of a few tenths of an SE point per level.

## How much does each person's stress vary?

| participant | days | mean stress | SD | levels used | share on most common level | min | max |
|---|---|---|---|---|---|---|---|
| p12 | 2 | 3.00 | 0.00 | 1 | 1.00 | 3 | 3 |
| p02 | 94 | 2.98 | 0.15 | 2 | 0.98 | 2 | 3 |
| p03 | 42 | 3.07 | 0.26 | 2 | 0.93 | 3 | 4 |
| p01 | 137 | 3.12 | 0.33 | 2 | 0.88 | 3 | 4 |
| p11 | 106 | 3.16 | 0.42 | 3 | 0.86 | 3 | 5 |
| p13 | 34 | 3.77 | 0.48 | 5 | 0.76 | 2 | 4 |
| p14 | 103 | 3.26 | 0.54 | 3 | 0.64 | 2 | 4 |
| p15 | 92 | 2.47 | 0.64 | 4 | 0.58 | 1 | 4 |
| p10 | 82 | 3.50 | 0.65 | 4 | 0.48 | 2 | 5 |
| p06 | 144 | 3.10 | 0.69 | 3 | 0.51 | 2 | 4 |
| p16 | 81 | 2.99 | 0.70 | 4 | 0.59 | 2 | 5 |
| p07 | 128 | 2.71 | 0.75 | 5 | 0.45 | 1 | 4 |
| p05 | 107 | 3.51 | 0.80 | 5 | 0.54 | 2 | 6 |
| p08 | 96 | 2.83 | 0.85 | 4 | 0.36 | 1 | 4 |
| p04 | 132 | 2.91 | 0.86 | 7 | 0.47 | 1 | 6 |
| p09 | 93 | 3.31 | 0.94 | 4 | 0.35 | 2 | 5 |

Across participants the stress SD ranges from 0.00 to 0.94 (median 0.64); 6 of 16 are flagged for low stress variation (p01, p02, p03, p11, p12, p13). Their slopes are less precise: the minimum detectable slope ranges from 0.71 to 7.14 SE points per level (median 1.14).

## Results per participant

| participant | stress SD | slope | SE | min. detectable (80%) | p (shuffle) | BH q | p (circular shift) | BH q (circ.) | mixed-model slope | low stress variation |
|---|---|---|---|---|---|---|---|---|---|---|
| p01 | 0.331 | -0.253 | 0.615 | 1.723 | 0.6735 | 0.930 | 0.6424 | 0.990 | -0.167 | yes |
| p02 | 0.145 | 0.700 | 2.550 | 7.140 | 0.8129 | 0.944 | 0.8264 | 1.000 | -0.096 | yes |
| p03 | 0.261 | 0.050 | 1.698 | 4.753 | 0.9787 | 1.000 | 0.9848 | 1.000 | -0.137 | yes |
| p04 | 0.862 | -0.238 | 0.254 | 0.710 | 0.3513 | 0.930 | 0.3311 | 0.942 | -0.110 |  |
| p05 | 0.804 | -0.269 | 0.347 | 0.973 | 0.4438 | 0.930 | 0.5298 | 0.942 | -0.185 |  |
| p06 | 0.693 | -0.196 | 0.321 | 0.900 | 0.5471 | 0.930 | 0.5000 | 0.942 | -0.180 |  |
| p07 | 0.747 | 0.078 | 0.362 | 1.013 | 0.8260 | 0.944 | 0.8897 | 1.000 | -0.111 |  |
| p08 | 0.854 | -0.290 | 0.269 | 0.752 | 0.2865 | 0.930 | 0.3478 | 0.942 | -0.105 |  |
| p09 | 0.944 | 0.316 | 0.405 | 1.135 | 0.4383 | 0.930 | 0.4964 | 0.942 | -0.061 |  |
| p10 | 0.653 | 0.524 | 0.418 | 1.172 | 0.2107 | 0.930 | 0.1887 | 0.942 | -0.152 |  |
| p11 | 0.417 | -0.206 | 0.478 | 1.339 | 0.6681 | 0.930 | 0.6807 | 0.990 | -0.175 | yes |
| p12 | 0.000 |  |  |  | 1.0000 | 1.000 | 1.0000 | 1.000 | -0.210 | yes |
| p13 | 0.479 | -0.596 | 0.973 | 2.725 | 0.5473 | 0.930 | 0.5111 | 0.942 | -0.119 | yes |
| p14 | 0.542 | -0.509 | 0.637 | 1.783 | 0.4388 | 0.930 | 0.4815 | 0.942 | -0.027 |  |
| p15 | 0.637 | -0.153 | 0.394 | 1.102 | 0.6975 | 0.930 | 0.8296 | 1.000 | -0.137 |  |
| p16 | 0.698 | -0.555 | 0.347 | 0.972 | 0.1171 | 0.930 | 0.2560 | 0.942 | -0.116 |  |

## Summary

- **Significant after BH (shuffle test): 0 of 16**. Nominal p < 0.05 before correction: 0 of 16 (about 0.8 expected by chance alone).
- **Significant after BH (circular-shift test): 0 of 16**.
- **Direction:** 10 negative slopes and 5 positive slopes out of 15 (sign test p = 0.30). Among the significant ones: 0 negative, 0 positive.
- **Sensitivity: BH among the 10 participants with adequate stress variation only:** 0 significant.

## Comparison with the mixed model's random slopes

Descriptive random-intercept + random-slope model on all participants (`se_next ~ stress centred on the person's own mean`, in-sample):

- Average slope (fixed effect): -0.131 SE points per stress level.
- Random-slope SD: 0.049 SE points per stress level; the estimate is at the boundary (intercept-slope correlation -1.00 is degenerate): the model finds essentially no between-person spread in slopes.
- Spread of the per-person OLS slopes: SD 0.379, against a typical standard error of 0.911 per person. Heterogeneity test across the 15 people with a slope (Cochran's Q = 6.9, p = 0.94); DerSimonian-Laird estimate of the real between-person SD of slopes: 0.000. The two analyses agree: the person-to-person differences in OLS slopes are no larger than their sampling noise.
- The mixed model's person slopes have SD 0.048 (it shrinks every person towards the average), so they are nearly identical; a rank correlation with the OLS slopes would not be informative.
- For reference, the pre-specified `mixed_effects` model in E6 (anchored target, random slope on `stress_dev`, refitted in each leave-one-participant-out fold) estimated a random-slope SD of 0.217 SE points per stress level on average (range 0.094 to 0.537). The two are not directly comparable (different target and per-fold refits) but are both small relative to the noise.

## Limitations

- Exploratory and not pre-declared. With 16 people and about 100 days each, a per-person test has little power for the effect sizes in E10 (see the minimum detectable slopes); 'not significant' means not enough evidence for that person, not 'no effect'.
- Naive standard errors and the shuffle test assume exchangeable days. The circular-shift test is the autocorrelation-aware check; where the two disagree, trust the circular-shift result.
- People with almost constant stress cannot show an effect whatever their true sensitivity; their non-significance says nothing about them.
- Slopes describe association in these data; they are not causal effects, and the what-if curves of the main model describe the model, not causation.
