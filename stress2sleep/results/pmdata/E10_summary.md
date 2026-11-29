# E10: calibrated power analysis (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).**

## Question

If stress really changed next-night sleep efficiency by a given amount in a study like PMData (same number of people, days, stress and SE variability), how often would the project's pipeline - ridge, leave-one-participant-out, within-person stress permutation test - report an effect that beats the permutation null? Power = share of simulated studies with permutation p <= 0.05.

## Setup

- Synthetic structural model calibrated to **all** PMData participants (`calibrate_from_real`). This is a study-design calculation, not a held-out evaluation, so using all of PMData for calibration is intended. Calibrated values: 16 participants x 102 days, mean stress 3.09 (within-person SD 0.66, AR 0.24), mean SE 87.4 (between-person SD 1.84), night-noise SD 0.22.
- The stress effect is set separately for each effect size so that the model's own true gain (SE points gained if today's stress were one level lower, averaged over days with stress >= 2) equals the target. The 'realised true gain' column is the average actually obtained in the simulated studies.
- 20 simulated studies per effect size, ridge only, 19 within-person permutations, leave-one-participant-out. The same 20 data seeds are used for every effect size, so differences between rows are not simulation noise.

## Result

| target gain (SE pts per level) | effect_scale | realised true gain | sims | detected | power | CI lo | CI hi | mean est. gain (ridge) | mean null gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.000 | 20 | 2 | 0.10 | 0.03 | 0.30 | 0.012 | -0.003 |
| 0.250 | 0.131 | 0.257 | 20 | 14 | 0.70 | 0.48 | 0.85 | 0.268 | -0.002 |
| 0.500 | 0.265 | 0.515 | 20 | 20 | 1.00 | 0.84 | 1.00 | 0.529 | -0.000 |
| 1.000 | 0.538 | 1.028 | 20 | 20 | 1.00 | 0.84 | 1.00 | 1.064 | 0.002 |
| 1.500 | 0.820 | 1.542 | 20 | 20 | 1.00 | 0.84 | 1.00 | 1.618 | 0.004 |

CI = 95% Wilson interval for the power. With 20 simulations these intervals are wide (roughly +/- 0.2 around 50%), so read the table as a rough dose-response, not as exact power values.

**Smallest effect detected in at least 80% of simulated studies: 0.50 SE points per stress level** (first grid value with power >= 0.80); linear interpolation between grid values puts the 80% point near 0.33.

False-positive rate at effect 0: 2 of 20 simulated studies (0.10; a valid test is expected near or below 0.05, and with only 20 simulations this is a rough check). With 19 permutations the smallest possible p-value is 0.05, so 'detected' at effect 0 is expected in about 1 of 20 studies (0.05); getting 2 or more of 20 at that rate is not unusual (binomial p = 0.26), so this is no evidence of an inflated false-positive rate. 'Detected' means the observed gain exceeded all 19 permuted gains.

For context: on the real PMData the ridge model's estimated gain was -0.017 SE points per level (permutation p = 0.55). In these simulations the ridge estimate is on average 1.04 times the true gain, so it is not systematically shrunk or inflated under this model, and an estimate of -0.02 is closest to the zero-effect row.

Reading the PMData null with this table: under the model's assumptions, a true effect of about 0.5 SE points per stress level or more would almost always have been detected, so such an effect is unlikely; an effect around or below 0.33 (where power drops under 80%) is not excluded by 16 people.

## How to read this

- A non-significant PMData result is only informative about effects the design could have detected. Effects smaller than the 80%-power point above cannot be ruled out by the PMData null result.
- Power depends on the model's assumptions (linear effect, the same effect for everyone, the calibrated stress and SE variability). A person-specific or non-linear effect would change it.
- The calibration uses PMData's marginal distributions only; the real within-person stress -> SE slope in PMData was close to zero, which is why the effect size is set by hand on a grid.
- Exploratory follow-up: the effect-size grid was fixed in NEXT_STEPS before results existed, but this analysis itself was not part of the pre-specified plan.
