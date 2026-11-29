# E14: LifeSnaps replication

**Pre-specified replication (rules in NEXT_STEPS.md, section 'E14 (approved)', written before any LifeSnaps model was run); associations, not causal effects.**

## Verdict (H1)

**H1 not supported: ridge with the previous day's tension share is not significantly better than the personal baseline (a tie; the simpler baseline is preferred).**

## Selection (participants and nights lost at every step)

| step | participants | nights | participants_lost | nights_lost |
|---|---|---|---|---|
| all daily rows | 71 | 7410 | 0 | 0 |
| rows with a sleep record | 69 | 3551 | 2 | 3859 |
| time in bed 180-960 min and minutesAsleep > 0 | 65 | 3452 | 4 | 99 |
| + tension share on day D-1 (09:00-20:59 answers) = eligible nights | 53 | 1670 | 12 | 1782 |
| participants with >= 20 eligible nights (primary analysis set) | 31 | 1447 | 22 | 223 |
| participants with >= 10 eligible nights (sensitivity) | 44 | 1637 | 9 | 33 |

De-duplication of the hourly file: 70 extra rows over 70 duplicated (id, date, hour) keys dropped (first row kept); 69 keys were identical in every column and 0 contained a SEMA answer, so no tension value is affected.

## Primary analysis (analysis set: participants with >= 20 eligible nights)

31 participants, 1447 nights, identical rows for every model. Leave-one-participant-out.

| model | pooled MAE | mean per-participant MAE | diff vs baseline | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|
| ridge (tension share on day D-1 + baseline) | 2.252 | 2.233 | +0.016 | -0.002 to +0.036 | 0.2639 |
| random forest (same inputs) | 2.268 | 2.247 | +0.029 | +0.001 to +0.062 | 0.1694 |
| personal baseline only | 2.235 | 2.218 | - | - | - |

Primary test: ridge vs the personal baseline, two-sided paired Wilcoxon over participants on per-participant MAE (negative difference = ridge better).

### Secondary (Holm over 2)

| test | raw p | Holm p |
|---|---|---|
| random forest vs personal baseline (Wilcoxon) | 0.1694 | 0.3388 |
| ridge stress effect, within-person permutation test (one-sided, 199 permutations) | 0.4600 | 0.4600 |

The ridge effect (predicted SE with tension share 0 minus predicted SE with share 1) is +0.032 SE points; the permutation null has mean +0.027 (SD 0.269).

### TOST equivalence of the ridge effect

| estimate | 90% CI lo | 90% CI hi | bound | p lower | p upper | TOST p |
|---|---|---|---|---|---|---|
| +0.032 | +0.017 | +0.048 | 0.80 | 0.0005 | 0.0005 | 0.0005 |

**Equivalence within +-0.80 SE points (tension share 0 vs 1) is concluded** (both one-sided p < 0.05; the 90% CI lies inside the bounds).

Caution on the interval: the cluster bootstrap resamples participants but keeps the out-of-fold models fixed, so its CI (0.031 wide) mainly reflects how little the effect varies between nights and understates the uncertainty. As a rough post-hoc cross-check (not pre-specified), the spread of the permutation null (SD 0.27) gives -0.41 to +0.47, which also lies inside +-0.80.

## Sensitivity analyses (reported, not part of the verdict)

| analysis | participants | nights | diff vs baseline | 95% CI | Wilcoxon p | effect | 90% CI lo | 90% CI hi | equivalent |
|---|---|---|---|---|---|---|---|---|---|
| primary (reference) | 31 | 1447 | +0.016 | -0.002 to +0.036 | 0.2639 | +0.032 | +0.017 | +0.048 | True |
| analysis set >= 10 nights | 44 | 1637 | +0.012 | -0.007 to +0.032 | 0.4695 | +0.020 | +0.009 | +0.032 | True |
| Fitbit sleep_efficiency as outcome | 31 | 1447 | -0.016 | -0.050 to +0.011 | 0.5814 | -0.545 | -0.563 | -0.529 | True |
| any tense answer (max) as input | 31 | 1447 | +0.014 | -0.004 to +0.034 | 0.2474 | +0.055 | +0.044 | +0.066 | True |
| same-day answers (AUDIT, after the night) | 33 | 1489 | +0.010 | -0.013 to +0.036 | 0.8462 | +0.019 | +0.002 | +0.036 | True |

The same-day run is labelled an audit: with the evidence that row D is the night ending on D, answers on day D come after that night.

## Limitations

- Without start times, long daytime sleeps inside the 180-960 minute window cannot be detected; the 18:00-06:00 rule of PMData cannot be applied.
- Tension is a binary SEMA flag aggregated to a share of 1-3 answers per day; the effect unit is 'share 0 vs 1', not comparable with PMData's 1-5 scale.
- Many days are missing (watch wear, prompt compliance); participants are very unbalanced; the sample is small and the TOST bound comes from a power simulation that does not simulate missing days.
- Associations in these data, not causal effects.
