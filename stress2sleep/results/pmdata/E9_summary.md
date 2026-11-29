# E9: both directions (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).** Added after the main results were known; treat everything here as hypothesis-generating.

## 1. When is stress reported? (checked before running anything)

`effective_time_frame` in `wellness.csv`, converted to local time (Europe/Oslo); 1747 reports from 16 participants.

- Median report time 9.2 h; **75% of reports are between 05:00 and 12:00**, 14% between 12:00 and 18:00 and 11% in the evening or night (18:00 to 05:00).
- Busiest hours: 09:00 (29%), 08:00 (13%), 07:00 (13%).
- On 1422 days with both a report and a night that ended that morning, the earliest report was made **after** the wake-up time on 94.9% of days (median gap 1.4 h after waking; 5th percentile -0.0 h).
- On 1425 days with a report and that evening's night, the latest report was made before going to bed on 99.4% of days.

So stress is mostly a morning report. For direction B (last night's SE -> the next day's stress) the night has almost always ended before the report, so using it is not a look into the future; the exceptions are handled by the sensitivity runs below, which keep only days where the order demonstrably holds. Hour histogram: `E9_hours.csv`; per participant: `E9_hours_by_participant.csv`.

## 2. Design

Both directions use the same machinery: leave-one-participant-out folds (identical for all four models within a direction), the project's ridge (median imputation, standardisation, alpha = 1, fitted on the training participants only), per-participant MAE, paired Wilcoxon over participants and a 2,000-resample participant bootstrap. The question in each direction is whether the *other* variable adds anything beyond the person's own history.

- **A: today's stress -> tonight's SE.** Target: SE of the night day d -> d+1. Controls: SE baseline (past nights) and last night's SE. Predictor added: today's stress.
- **B: tonight's SE -> tomorrow's stress.** Target: stress reported on day d+1. Controls: the person's mean stress on days before d and today's stress. Predictor added: SE of the night d -> d+1 (which ends the morning of d+1).

Rows are participant-days with the target and the predictor present, so the analyses use different row sets:

| analysis | rows | participants |
|---|---|---|
| A: today's stress -> tonight's SE | 1414 | 16 |
| B: tonight's SE -> tomorrow's stress | 1218 | 16 |
| A (sensitivity: stress reported before bedtime) | 1405 | 16 |
| B (sensitivity: next-day report after waking) | 1164 | 16 |

## 3. Results

MAE is in SE points for A and in stress levels (1-5) for B, so it is not comparable across directions. 'Pooled' averages over all rows; 'mean over participants' averages each person's MAE (the unit of the tests), so the two can rank models differently when people contribute different numbers of days.

| direction | model | MAE (pooled) | MAE (mean over participants) |
|---|---|---|---|
| A: today's stress -> tonight's SE | population_mean | 2.698 | 2.531 |
| A: today's stress -> tonight's SE | personal_baseline | 2.171 | 2.127 |
| A: today's stress -> tonight's SE | ridge_controls_only | 2.179 | 2.109 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor | 2.181 | 2.112 |
| B: tonight's SE -> tomorrow's stress | population_mean | 0.510 | 0.546 |
| B: tonight's SE -> tomorrow's stress | personal_baseline | 0.522 | 0.532 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_only | 0.479 | 0.499 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor | 0.478 | 0.497 |
| A (sensitivity: stress reported before bedtime) | population_mean | 2.707 | 2.537 |
| A (sensitivity: stress reported before bedtime) | personal_baseline | 2.174 | 2.130 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_only | 2.184 | 2.114 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor | 2.185 | 2.116 |
| B (sensitivity: next-day report after waking) | population_mean | 0.499 | 0.541 |
| B (sensitivity: next-day report after waking) | personal_baseline | 0.507 | 0.523 |
| B (sensitivity: next-day report after waking) | ridge_controls_only | 0.461 | 0.488 |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor | 0.459 | 0.486 |

Paired tests over participants (negative MAE diff = the added variable helps). The primary comparison is 'vs ridge_controls_only', Holm-adjusted over the two main directions; the comparison with the personal baseline is secondary; sensitivity runs are not in the Holm family.

| direction | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (primary) |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs ridge_controls_only | 0.002 | 0.000 | 0.005 | 0.4637 | 0.4637 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs personal_baseline | -0.015 | -0.068 | 0.022 | 0.7436 |  |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs ridge_controls_only | -0.002 | -0.006 | 0.002 | 0.1754 | 0.3507 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs personal_baseline | -0.035 | -0.067 | -0.001 | 0.0386 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs ridge_controls_only | 0.002 | 0.000 | 0.004 | 0.2979 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs personal_baseline | -0.015 | -0.069 | 0.022 | 0.8209 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs ridge_controls_only | -0.002 | -0.005 | 0.002 | 0.2979 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs personal_baseline | -0.036 | -0.067 | -0.004 | 0.0214 |  |

Descriptive within-person association (each variable centred on the participant's own mean; OLS with the controls; participant bootstrap CI; complete cases only; units are target units per predictor unit: SE points per stress level for A, stress levels per SE point for B):

| direction | within-person slope | CI lo | CI hi | standardised | rows | participants |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | -0.069 | -0.220 | 0.098 | -0.017 | 1317 | 15 |
| B: tonight's SE -> tomorrow's stress | -0.015 | -0.028 | -0.001 | -0.061 | 1206 | 16 |
| A (sensitivity: stress reported before bedtime) | -0.059 | -0.214 | 0.103 | -0.014 | 1309 | 15 |
| B (sensitivity: next-day report after waking) | -0.014 | -0.027 | -0.000 | -0.057 | 1155 | 16 |

## 4. Plain-language reading

- **A: today's stress -> tonight's SE**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.002 (95% CI +0.000 to +0.005), Holm p = 0.464. Within-person association -0.069 SE points per stress level (95% CI -0.220 to +0.098; standardised -0.02); the interval includes zero.
- **B: tonight's SE -> tomorrow's stress**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference -0.002 (95% CI -0.006 to +0.002), Holm p = 0.351. Within-person association -0.015 stress levels per SE point (95% CI -0.028 to -0.001; standardised -0.06); the interval excludes zero. The in-sample association is distinguishable from zero but too small to improve out-of-sample prediction, so it is a weak hint at most.
- **A (sensitivity: stress reported before bedtime)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.002 (95% CI +0.000 to +0.004), Wilcoxon p = 0.298 (sensitivity run, not in the Holm family). Within-person association -0.059 SE points per stress level (95% CI -0.214 to +0.103; standardised -0.01); the interval includes zero.
- **B (sensitivity: next-day report after waking)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference -0.002 (95% CI -0.005 to +0.002), Wilcoxon p = 0.298 (sensitivity run, not in the Holm family). Within-person association -0.014 stress levels per SE point (95% CI -0.027 to -0.000; standardised -0.06); the interval excludes zero. The in-sample association is distinguishable from zero but too small to improve out-of-sample prediction, so it is a weak hint at most.

## 5. Limitations

- Exploratory and not pre-declared; two directions and two sensitivity runs were looked at, so a single small p-value would be a hint, not a finding.
- An association in either direction does not say which variable drives the other. Stress and SE are autocorrelated, and a shared third factor (illness, workload, weekday) can create both directions.
- Report times are timestamps of the app entry; the content may refer to the previous day or the whole day. Stress is a single self-rating on a 1-5 scale.
- 16 participants is a small number of units; ties mean 'not enough evidence', not 'no effect'.
- The what-if curves of the main model describe the model, not causation; nothing here changes that.
