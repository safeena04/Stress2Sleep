# E9: both directions (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).** Added after the main results were known; treat everything here as hypothesis-generating.

## 1. When is stress reported? (checked before running anything)

`effective_time_frame` in `wellness.csv`, converted to local time (Europe/Oslo); 1747 reports from 16 participants.

- Median report time 9.2 h; **75% of reports are between 05:00 and 12:00**, 14% between 12:00 and 18:00 and 11% in the evening or night (18:00 to 05:00).
- Busiest hours: 09:00 (29%), 08:00 (13%), 07:00 (13%).
- On 1485 days with both a report and a night that ended that morning, the earliest report was made **after** the wake-up time on 94.7% of days (median gap 1.4 h after waking; 5th percentile -0.0 h).
- On 1488 days with a report and that evening's night, the latest report was made before going to bed on 99.4% of days.

So stress is mostly a morning report. For direction B (last night's SE -> the next day's stress) the night has almost always ended before the report, so using it is not a look into the future; the exceptions are handled by the sensitivity runs below, which keep only days where the order demonstrably holds. Hour histogram: `E9_hours.csv`; per participant: `E9_hours_by_participant.csv`.

## 2. Design

Both directions use the same machinery: leave-one-participant-out folds (identical for all four models within a direction), the project's ridge (median imputation, standardisation, alpha = 1, fitted on the training participants only), per-participant MAE, paired Wilcoxon over participants and a 2,000-resample participant bootstrap. The question in each direction is whether the *other* variable adds anything beyond the person's own history.

- **A: today's stress -> tonight's SE.** Target: SE of the night day d -> d+1. Controls: SE baseline (past nights) and last night's SE. Predictor added: today's stress.
- **B: tonight's SE -> tomorrow's stress.** Target: stress reported on day d+1. Controls: the person's mean stress on days before d and today's stress. Predictor added: SE of the night d -> d+1 (which ends the morning of d+1).

Rows are participant-days with the target and the predictor present, so the analyses use different row sets:

| analysis | rows | participants |
|---|---|---|
| A: today's stress -> tonight's SE | 1473 | 16 |
| B: tonight's SE -> tomorrow's stress | 1260 | 16 |
| A (sensitivity: stress reported before bedtime) | 1464 | 16 |
| B (sensitivity: next-day report after waking) | 1205 | 16 |

## 3. Results

MAE is in SE points for A and in stress levels (1-5) for B, so it is not comparable across directions. 'Pooled' averages over all rows; 'mean over participants' averages each person's MAE (the unit of the tests), so the two can rank models differently when people contribute different numbers of days.

| direction | model | MAE (pooled) | MAE (mean over participants) |
|---|---|---|---|
| A: today's stress -> tonight's SE | population_mean | 2.674 | 2.853 |
| A: today's stress -> tonight's SE | personal_baseline | 2.171 | 2.697 |
| A: today's stress -> tonight's SE | ridge_controls_only | 2.181 | 2.626 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor | 2.183 | 2.629 |
| B: tonight's SE -> tomorrow's stress | population_mean | 0.513 | 0.548 |
| B: tonight's SE -> tomorrow's stress | personal_baseline | 0.526 | 0.523 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_only | 0.484 | 0.497 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor | 0.482 | 0.499 |
| A (sensitivity: stress reported before bedtime) | population_mean | 2.683 | 2.859 |
| A (sensitivity: stress reported before bedtime) | personal_baseline | 2.174 | 2.701 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_only | 2.186 | 2.633 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor | 2.187 | 2.636 |
| B (sensitivity: next-day report after waking) | population_mean | 0.502 | 0.549 |
| B (sensitivity: next-day report after waking) | personal_baseline | 0.511 | 0.527 |
| B (sensitivity: next-day report after waking) | ridge_controls_only | 0.466 | 0.494 |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor | 0.464 | 0.492 |

Paired tests over participants (negative MAE diff = the added variable helps). The primary comparison is 'vs ridge_controls_only', Holm-adjusted over the two main directions; the comparison with the personal baseline is secondary; sensitivity runs are not in the Holm family.

| direction | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (primary) |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs ridge_controls_only | 0.003 | -0.001 | 0.009 | 0.3225 | 0.6450 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs personal_baseline | -0.067 | -0.238 | 0.027 | 0.8999 |  |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs ridge_controls_only | 0.002 | -0.004 | 0.010 | 0.7057 | 0.7057 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs personal_baseline | -0.024 | -0.062 | 0.017 | 0.1591 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs ridge_controls_only | 0.003 | -0.001 | 0.008 | 0.3755 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs personal_baseline | -0.065 | -0.232 | 0.028 | 0.8999 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs ridge_controls_only | -0.002 | -0.006 | 0.002 | 0.2979 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs personal_baseline | -0.035 | -0.066 | -0.003 | 0.0250 |  |

Descriptive within-person association (each variable centred on the participant's own mean; OLS with the controls; participant bootstrap CI; complete cases only; units are target units per predictor unit: SE points per stress level for A, stress levels per SE point for B):

| direction | within-person slope | CI lo | CI hi | standardised | rows | participants |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | -0.097 | -0.258 | 0.069 | -0.024 | 1390 | 15 |
| B: tonight's SE -> tomorrow's stress | -0.016 | -0.029 | -0.002 | -0.064 | 1248 | 16 |
| A (sensitivity: stress reported before bedtime) | -0.088 | -0.253 | 0.073 | -0.021 | 1382 | 15 |
| B (sensitivity: next-day report after waking) | -0.016 | -0.029 | -0.002 | -0.065 | 1196 | 16 |

## 4. Plain-language reading

- **A: today's stress -> tonight's SE**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.003 (95% CI -0.001 to +0.009), Holm p = 0.645. Within-person association -0.097 SE points per stress level (95% CI -0.258 to +0.069; standardised -0.02); the interval includes zero.
- **B: tonight's SE -> tomorrow's stress**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.002 (95% CI -0.004 to +0.010), Holm p = 0.706. Within-person association -0.016 stress levels per SE point (95% CI -0.029 to -0.002; standardised -0.06); the interval excludes zero. The in-sample association is distinguishable from zero but too small to improve out-of-sample prediction, so it is a weak hint at most.
- **A (sensitivity: stress reported before bedtime)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.003 (95% CI -0.001 to +0.008), Wilcoxon p = 0.375 (sensitivity run, not in the Holm family). Within-person association -0.088 SE points per stress level (95% CI -0.253 to +0.073; standardised -0.02); the interval includes zero.
- **B (sensitivity: next-day report after waking)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference -0.002 (95% CI -0.006 to +0.002), Wilcoxon p = 0.298 (sensitivity run, not in the Holm family). Within-person association -0.016 stress levels per SE point (95% CI -0.029 to -0.002; standardised -0.06); the interval excludes zero. The in-sample association is distinguishable from zero but too small to improve out-of-sample prediction, so it is a weak hint at most.

## 5. Limitations

- Exploratory and not pre-declared; two directions and two sensitivity runs were looked at, so a single small p-value would be a hint, not a finding.
- An association in either direction does not say which variable drives the other. Stress and SE are autocorrelated, and a shared third factor (illness, workload, weekday) can create both directions.
- Report times are timestamps of the app entry; the content may refer to the previous day or the whole day. Stress is a single self-rating on a 1-5 scale.
- 16 participants is a small number of units; ties mean 'not enough evidence', not 'no effect'.
- The what-if curves of the main model describe the model, not causation; nothing here changes that.
