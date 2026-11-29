# E12: equivalence test of the ridge stress effect (pmdata)

**New pre-specified analysis (hypotheses and primary test written in NEXT_STEPS.md before any number was seen); describes associations in these data, not causal effects.**

## Question and rule (from NEXT_STEPS.md)

Can the ridge stress effect under strict alignment (today's stress -> tonight's SE) be shown to be negligible? Estimate: the E5 quantity, the out-of-fold ridge prediction of the SE gain if today's stress were one level lower, averaged over nights with stress >= 2. Bounds +-0.5 SE points per stress level (the smallest effect E10 detects with 80% power). Participant-cluster bootstrap (2,000 resamples of whole participants), 90% percentile CI, two one-sided bootstrap p-values, TOST p = the larger one.

## Result

| estimate | 90% CI lo | 90% CI hi | lower bound | upper bound | p lower (H0: effect <= -bound) | p upper (H0: effect >= +bound) | TOST p |
|---|---|---|---|---|---|---|---|
| -0.0174 | -0.0741 | 0.0525 | -0.50 | +0.50 | 0.0005 | 0.0005 | 0.0005 |

**Equivalence within +-0.5 SE points per stress level is concluded**: both one-sided p-values are below 0.05 and the 90% CI lies inside the bounds.

Based on 1401 nights with stress >= 2 from 16 participants. Bootstrap SD of the estimate 0.039. The point estimate is the same quantity as the E5 ridge estimate (-0.017 in `E5_permutation_test.csv`).

## Limitations

- The bootstrap resamples participants but does not refit the out-of-fold models, so the interval reflects which participants were evaluated, not the variability of model fitting. With 16 participants the CI is approximate.
- The +-0.5 bound is the design sensitivity of E10 (a statement about what this study could detect), not a clinically established smallest effect of interest. A narrower bound could not be tested with this sample.
- The estimate describes what the ridge model predicts for these data, not a causal effect of stress on sleep.
