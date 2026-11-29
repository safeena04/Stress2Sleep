# E13: MMASH sanity check

**Exploratory, between-person sanity check (one night per participant); pre-specified in NEXT_STEPS.md before any MMASH analysis was run; associations, not causal effects, not a forecasting model.**

## Question and rule (from NEXT_STEPS.md)

**H1:** across participants, a higher Daily Stress Inventory score goes with lower actigraphic sleep efficiency (negative Spearman correlation). **H1 is supported only if the one-sided p < 0.05 with rho < 0.** Secondary (Holm over 4, not in the verdict): STAI state and trait anxiety, before-sleep cortisol, daytime HRV (median 5-minute RMSSD before bedtime).

## Verdict (H1)

**H1 not supported: the Daily Stress Inventory score and sleep efficiency do not show a significant negative correlation (one-sided p >= 0.05 or rho >= 0).**

## Data

- MMASH, `C:\Users\rkred\Downloads\mmash-1.0.0\multilevel-monitoring-of-activity-and-sleep-in-healthy-people-1.0.0\DataPaper`; files used: user_info, sleep, questionnaire, saliva, RR. 22 users, 21 with a night in `sleep.csv` (in bed 18:00-06:00); excluded for having no night: user_11.
- Outcome: sleep efficiency of the night = 100 x total sleep time / minutes in bed over the in-bed periods of that night (mean 83.6%, SD 6.8, range 73.5 to 94.2).
- Only measures taken before the sleep: Daily Stress Inventory and STAI from the questionnaire, the 'before sleep' saliva sample, RR intervals before the in-bed time. The 'wake up' saliva sample, the morning PANAS items, MEQ and PSQI are not used. `questionnaire.csv` has no timestamp, so 'before the sleep' for the questionnaires rests on the dataset's design and cannot be checked from the files.
- Missing stai_trait: user_7.
- Missing cortisol_before_sleep: user_21.

## Results (between-person Spearman correlations with sleep efficiency)

| measure | n | Spearman rho | 95% bootstrap CI | one-sided p (rho < 0) | two-sided p | Holm p (secondary family of 4) | expected direction | min. detectable |rho| (80% power, two-sided) |
|---|---|---|---|---|---|---|---|---|
| Daily Stress Inventory score (primary) | 21 | +0.062 | -0.35 to +0.46 | 0.606 | 0.788 | - | negative | 0.62 |
| STAI state anxiety | 21 | +0.528 | +0.06 to +0.85 | 0.993 | 0.014 | 0.056 | negative | 0.62 |
| STAI trait anxiety | 20 | +0.039 | -0.46 to +0.51 | 0.565 | 0.870 | 0.870 | negative | 0.63 |
| Before-sleep cortisol | 20 | +0.295 | -0.22 to +0.70 | 0.896 | 0.207 | 0.621 | negative | 0.63 |
| Daytime HRV (median 5-min RMSSD, ms) | 21 | +0.209 | -0.33 to +0.63 | 0.818 | 0.363 | 0.726 | positive | 0.62 |

## Minimum detectable correlation

With n = 22 people, a Spearman correlation must be at least about **|rho| = 0.55** to be detected with 80% power by the one-sided primary test at alpha = 0.05 (**0.60** for a two-sided test). With the 21 people who have a night the figures are 0.56 and 0.62. Fisher z with the Fieller variance factor for Spearman. Smaller associations, including moderate ones, cannot be detected with this sample, so a non-significant result is not evidence of no association.

## Plain-language reading

- Primary: rho = +0.06 (95% CI -0.35 to +0.46, n = 21); one-sided p = 0.606, two-sided p = 0.788. The direction is not negative, so the hypothesis is not supported.
- Secondary measures (reported only): STAI state anxiety rho = +0.53 (Holm p = 0.06); STAI trait anxiety rho = +0.04 (Holm p = 0.87); Before-sleep cortisol rho = +0.29 (Holm p = 0.62); Daytime HRV (median 5-min RMSSD, ms) rho = +0.21 (Holm p = 0.73).

## Limitations

- Between-person, one night per participant, healthy adults monitored for 24 hours: it says nothing about whether stress changes sleep within a person from day to day (the PMData question), and nothing about forecasting.
- A very small sample; correlations of this size are unstable (see the bootstrap CI). The hypothesis was fixed in advance, the secondary family is corrected with Holm, and no other measures or windows were tried.
- Sleep efficiency is the actigraph's estimate; questionnaire timing cannot be verified from the files; HRV is a daytime summary that includes movement and exercise (median of 5-minute segments to limit this).
- Associations in these data, not causal effects.
