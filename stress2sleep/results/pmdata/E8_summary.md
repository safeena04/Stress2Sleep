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
| p12 | 1 | 3.00 | 0.00 | 1 | 1.00 | 3 | 3 |
| p02 | 94 | 2.98 | 0.15 | 2 | 0.98 | 2 | 3 |
| p03 | 42 | 3.07 | 0.26 | 2 | 0.93 | 3 | 4 |
| p01 | 137 | 3.12 | 0.33 | 2 | 0.88 | 3 | 4 |
| p11 | 106 | 3.16 | 0.42 | 3 | 0.86 | 3 | 5 |
| p13 | 34 | 3.77 | 0.48 | 5 | 0.76 | 2 | 4 |
| p14 | 102 | 3.26 | 0.54 | 3 | 0.64 | 2 | 4 |
| p15 | 92 | 2.47 | 0.64 | 4 | 0.58 | 1 | 4 |
| p10 | 82 | 3.50 | 0.65 | 4 | 0.48 | 2 | 5 |
| p16 | 29 | 2.86 | 0.69 | 4 | 0.62 | 2 | 5 |
| p06 | 143 | 3.10 | 0.70 | 3 | 0.51 | 2 | 4 |
| p07 | 127 | 2.71 | 0.75 | 5 | 0.45 | 1 | 4 |
| p05 | 107 | 3.51 | 0.80 | 5 | 0.54 | 2 | 6 |
| p08 | 95 | 2.85 | 0.84 | 4 | 0.37 | 1 | 4 |
| p04 | 132 | 2.91 | 0.86 | 7 | 0.47 | 1 | 6 |
| p09 | 91 | 3.30 | 0.95 | 4 | 0.34 | 2 | 5 |

Across participants the stress SD ranges from 0.00 to 0.95 (median 0.64); 6 of 16 are flagged for low stress variation (p01, p02, p03, p11, p12, p13). Their slopes are less precise: the minimum detectable slope ranges from 0.71 to 7.14 SE points per level (median 1.17).

## Results per participant

| participant | stress SD | slope | SE | min. detectable (80%) | p (shuffle) | BH q | p (circular shift) | BH q (circ.) | mixed-model slope | low stress variation |
|---|---|---|---|---|---|---|---|---|---|---|
| p01 | 0.331 | -0.253 | 0.615 | 1.723 | 0.6735 | 0.930 | 0.6424 | 0.990 | -0.135 | yes |
| p02 | 0.145 | 0.700 | 2.550 | 7.140 | 0.8129 | 0.967 | 0.8264 | 1.000 | -0.059 | yes |
| p03 | 0.261 | 0.050 | 1.698 | 4.753 | 0.9787 | 1.000 | 0.9848 | 1.000 | -0.103 | yes |
| p04 | 0.862 | -0.238 | 0.254 | 0.710 | 0.3513 | 0.930 | 0.3311 | 0.942 | -0.074 |  |
| p05 | 0.804 | -0.269 | 0.347 | 0.973 | 0.4438 | 0.930 | 0.5298 | 0.942 | -0.155 |  |
| p06 | 0.695 | -0.201 | 0.321 | 0.899 | 0.5344 | 0.930 | 0.4533 | 0.942 | -0.149 |  |
| p07 | 0.749 | 0.071 | 0.363 | 1.016 | 0.8460 | 0.967 | 0.8966 | 1.000 | -0.074 |  |
| p08 | 0.838 | -0.325 | 0.276 | 0.774 | 0.2457 | 0.930 | 0.3116 | 0.942 | -0.069 |  |
| p09 | 0.949 | 0.312 | 0.408 | 1.141 | 0.4444 | 0.930 | 0.4964 | 0.942 | -0.021 |  |
| p10 | 0.653 | 0.524 | 0.418 | 1.172 | 0.2107 | 0.930 | 0.1887 | 0.942 | -0.119 |  |
| p11 | 0.417 | -0.206 | 0.478 | 1.339 | 0.6681 | 0.930 | 0.6807 | 0.990 | -0.143 | yes |
| p12 | 0.000 |  |  |  | 1.0000 | 1.000 | 1.0000 | 1.000 | -0.104 | yes |
| p13 | 0.479 | -0.596 | 0.973 | 2.725 | 0.5473 | 0.930 | 0.5111 | 0.942 | -0.083 | yes |
| p14 | 0.544 | -0.528 | 0.639 | 1.790 | 0.4111 | 0.930 | 0.4741 | 0.942 | 0.016 |  |
| p15 | 0.637 | -0.153 | 0.394 | 1.102 | 0.6975 | 0.930 | 0.8296 | 1.000 | -0.102 |  |
| p16 | 0.693 | 0.497 | 0.439 | 1.230 | 0.2702 | 0.930 | 0.3840 | 0.942 | -0.078 |  |

## Summary

- **Significant after BH (shuffle test): 0 of 16**. Nominal p < 0.05 before correction: 0 of 16 (about 0.8 expected by chance alone).
- **Significant after BH (circular-shift test): 0 of 16**.
- **Direction:** 9 negative slopes and 6 positive slopes out of 15 (sign test p = 0.61). Among the significant ones: 0 negative, 0 positive.
- **Sensitivity: BH among the 10 participants with adequate stress variation only:** 0 significant.

## Comparison with the mixed model's random slopes

Descriptive random-intercept + random-slope model on all participants (`se_next ~ stress centred on the person's own mean`, in-sample):

- Average slope (fixed effect): -0.091 SE points per stress level.
- Random-slope SD: 0.048 SE points per stress level; the estimate is at the boundary (intercept-slope correlation -1.00 is degenerate): the model finds essentially no between-person spread in slopes.
- Spread of the per-person OLS slopes: SD 0.390, against a typical standard error of 0.914 per person. Heterogeneity test across the 15 people with a slope (Cochran's Q = 7.6, p = 0.91); DerSimonian-Laird estimate of the real between-person SD of slopes: 0.000. The two analyses agree: the person-to-person differences in OLS slopes are no larger than their sampling noise.
- The mixed model's person slopes have SD 0.046 (it shrinks every person towards the average), so they are nearly identical; a rank correlation with the OLS slopes would not be informative.
- For reference, the pre-specified `mixed_effects` model in E6 (anchored target, random slope on `stress_dev`, refitted in each leave-one-participant-out fold) estimated a random-slope SD of 0.746 SE points per stress level on average (range 0.085 to 2.369). The two are not directly comparable (different target and per-fold refits) but are both small relative to the noise.

## Limitations

- Exploratory and not pre-declared. With 16 people and about 100 days each, a per-person test has little power for the effect sizes in E10 (see the minimum detectable slopes); 'not significant' means not enough evidence for that person, not 'no effect'.
- Naive standard errors and the shuffle test assume exchangeable days. The circular-shift test is the autocorrelation-aware check; where the two disagree, trust the circular-shift result.
- People with almost constant stress cannot show an effect whatever their true sensitivity; their non-significance says nothing about them.
- Slopes describe association in these data; they are not causal effects, and the what-if curves of the main model describe the model, not causation.
