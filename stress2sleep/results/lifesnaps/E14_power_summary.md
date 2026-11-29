# E14 step 0: calibrated power simulation (run before any LifeSnaps model)

**Pre-specified replication (rules in NEXT_STEPS.md, section 'E14 (approved)', written before any LifeSnaps model was run); associations, not causal effects.**

## Setup

- Calibrated on marginals only (no quantity involving tension and SE together), from the primary analysis set of 31 participants (1447 eligible nights; night counts per participant as observed): mean SE 87.5, between-person SD 1.65, within-person SD 3.02, lag-1 autocorrelation 0.06; person-level mean tension share resampled from the observed distribution (mean 0.15), answers per day as observed, day-level share lag-1 autocorrelation 0.14 and within-person SD 0.27 matched by the persistence parameters rho = 0.8, kappa = 1.00.
- Test: the pre-specified ridge effect with the one-sided within-person permutation test (alpha 0.05), 99 permutations, 40 simulated studies per beta, the same data seeds for every beta; beta = the SE gain from tension share 0 to 1.

## Result

| effect beta (SE points, share 0 vs 1) | simulated studies | detected | power | CI lo | CI hi | mean estimated effect |
|---|---|---|---|---|---|---|
| 0 | 40 | 1 | 0.03 | 0.00 | 0.13 | 0.052 |
| 0.5 | 40 | 21 | 0.53 | 0.37 | 0.67 | 0.550 |
| 1 | 40 | 40 | 1.00 | 0.91 | 1.00 | 1.048 |
| 2 | 40 | 40 | 1.00 | 0.91 | 1.00 | 2.044 |
| 3 | 40 | 40 | 1.00 | 0.91 | 1.00 | 3.040 |
| 4 | 40 | 40 | 1.00 | 0.91 | 1.00 | 4.037 |
| 6 | 40 | 40 | 1.00 | 0.91 | 1.00 | 6.029 |
| 8 | 40 | 40 | 1.00 | 0.91 | 1.00 | 8.022 |

False-positive rate at beta = 0: 1 of 40 (0.03); expected about 0.05 with only 40 studies this is a rough check.

**The effect detected with 80% power is 0.789 SE points (linear interpolation of the power curve); rounded up to the next 0.05 this gives the TOST bound = 0.80 SE points (tension share 0 vs 1).**

## Limitations

- Real missing days and unequal gaps are not simulated, so the true power is somewhat lower and the bound somewhat optimistic.
- The effect is assumed linear, the same for everyone and acting on the previous day's share only. Associations, not causal effects.
