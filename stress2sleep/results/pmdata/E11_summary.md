# E11: timing audit (pmdata)

**New pre-specified analysis (hypotheses and primary test written in NEXT_STEPS.md before any number was seen); describes associations in these data, not causal effects.**

## Hypothesis and rule (from NEXT_STEPS.md)

**H1.** Wellness inputs reported the morning AFTER a night make that night look more predictable than inputs reported the day BEFORE it. **Primary test:** ridge, paired Wilcoxon over participants of the per-participant MAE, B vs A and C vs A, Holm-adjusted over these two. H1 is supported only if at least one has Holm p < 0.05 and the later alignment has the lower mean per-participant MAE.

## Verdict (H1)

**H1 not supported: no later alignment is significantly better than the strict one (a tie).**

## Design

The same night is predicted under three input alignments, scored on **identical rows**: 891 nights from 15 participants (nights for which the outcome and all three input sets exist; p12 and others with too few complete nights drop out). All alignments also get the personal baseline from earlier nights as a feature and as the anchor of the target; the personal baseline alone is the reference row. Leave-one-participant-out folds.

- **A strict:** day e-1 fatigue, mood, readiness, soreness, stress (reported before the night).
- **B morning-after:** day e items (reported after waking; sleep_quality and sleep_duration_h are NOT used).
- **C base-paper style:** days e-3 to e of the same items plus the previous night's SE.

**B and C use information that arrives after the night. They are audit models to measure how much the timing of the inputs matters; they are not forecasting models and must not be used to forecast.**

## Results on the common rows

| model | inputs | pooled MAE | mean per-participant MAE | pooled R2 |
|---|---|---|---|---|
| personal_baseline | personal baseline (no wellness inputs) | 1.9976 | 1.9511 | 0.3639 |
| ridge_A | A strict (day before) | 2.0014 | 1.9652 | 0.3639 |
| ridge_B | B morning-after (day of) | 1.9944 | 1.9360 | 0.3657 |
| ridge_C | C base-paper style (days e-3..e + previous SE) | 2.0052 | 1.9686 | 0.3608 |
| random_forest_A | A strict (day before) | 2.0386 | 1.9928 | 0.3492 |
| random_forest_B | B morning-after (day of) | 2.0080 | 1.9415 | 0.3575 |
| random_forest_C | C base-paper style (days e-3..e + previous SE) | 2.0054 | 1.9421 | 0.3642 |

### Primary test (ridge)

| ridge comparison | MAE diff (later - A) | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|
| B vs A | -0.0292 | -0.0750 | 0.0100 | 0.1070 | 0.2140 |
| C vs A | 0.0034 | -0.0284 | 0.0355 | 0.9341 | 0.9341 |

Negative = the later alignment predicts the night better than the strict one. 95% participant-bootstrap CIs (2,000 resamples).

### Secondary (not part of the verdict)

Random forest, same comparisons:

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|---|
| random_forest | B vs A | -0.0513 | -0.1079 | -0.0070 | 0.0730 | 0.0730 |
| random_forest | C vs A | -0.0507 | -0.0888 | -0.0189 | 0.0103 | 0.0205 |

Each alignment against the personal baseline alone (negative = the wellness inputs help):

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (3 tests per model) |
|---|---|---|---|---|---|---|
| ridge | A vs personal baseline | 0.0141 | -0.0102 | 0.0387 | 0.4212 | 0.8424 |
| ridge | B vs personal baseline | -0.0151 | -0.0526 | 0.0191 | 0.2293 | 0.6879 |
| ridge | C vs personal baseline | 0.0176 | -0.0276 | 0.0663 | 0.6387 | 0.8424 |
| random_forest | A vs personal baseline | 0.0418 | 0.0172 | 0.0634 | 0.0084 | 0.0251 |
| random_forest | B vs personal baseline | -0.0095 | -0.0676 | 0.0389 | 0.9780 | 1.0000 |
| random_forest | C vs personal baseline | -0.0090 | -0.0547 | 0.0335 | 0.9780 | 1.0000 |

Out-of-fold block permutation importance of each wellness item under B (MAE increase when the item is shuffled within the held-out participant's nights; larger = the model relies on it more):

| model | item shuffled (under B) | MAE increase | SD over 10 repeats |
|---|---|---|---|
| random_forest | fatigue | 0.0141 | 0.0057 |
| random_forest | stress | 0.0044 | 0.0041 |
| random_forest | soreness | 0.0036 | 0.0026 |
| random_forest | mood | -0.0020 | 0.0025 |
| random_forest | readiness | -0.0059 | 0.0029 |
| ridge | fatigue | 0.0142 | 0.0035 |
| ridge | stress | 0.0068 | 0.0028 |
| ridge | readiness | -0.0006 | 0.0005 |
| ridge | mood | -0.0009 | 0.0018 |
| ridge | soreness | -0.0024 | 0.0012 |

## Plain-language reading

- Ridge, B vs A: -0.029 SE points per participant (95% CI -0.075 to +0.010, Holm p = 0.214); C vs A: +0.003 (CI -0.028 to +0.036, Holm p = 0.934).
- Against the personal baseline alone, ridge with strict inputs (A) is +0.014 and with morning-after inputs (B) -0.015 SE points per participant (Holm-adjusted p-values in the reference table).
- The wellness item the ridge relies on most under B is **fatigue** (MAE increase 0.014 when shuffled); all other items matter less.

## Limitations

- Only nights with every input set present are used (891, fewer than the full data), so these MAEs are not comparable with E6; they are comparable across A, B, C and the baseline, which is the point.
- Differences are small compared with the person-to-person spread; with this number of participants a tie means not enough evidence, not equality. The test is two-sided, but H1 is only counted as supported if the later alignment is the better one.
- Item reports are single self-ratings; reports on day e are made after waking on about 95% of days (E9), so B mostly reflects how the person feels after the night, which is exactly what the audit is meant to expose.
- Associations in these data, not causal effects.
