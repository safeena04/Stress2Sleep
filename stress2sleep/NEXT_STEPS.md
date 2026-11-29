# Next steps: five-model comparison and weighting

Do the tasks in order. After each task run `python -m pytest -q`, show the result, and stop
for confirmation before the next task. Follow every rule in `CLAUDE.md`.

Context from the first PMData run (16 people, 1,473 nights; that run used 10-fold grouped CV over
participants, before the protocol became true leave-one-participant-out, so later numbers can differ slightly):
the personal-baseline model (mean SE of past nights) had MAE 2.171 / R² 0.257; ridge 2.191;
monotone boosting 2.270; stress permutation test p = 0.40 (ridge) and 0.75 (monotone boosting).
The personal baseline is the strongest signal, so the weighting tasks focus on it.

---

## Task 0: housekeeping
- In `app/data/synthetic.py` and `app/features.py` replace `.dayofweek` with `.day_of_week`
  (pandas deprecation).
- Make `--only` in `scripts/run_experiments.py` work for `--source pmdata` too (today pmdata
  always runs E1, E4 and E5).

## Task 1: five model families
Keep the existing kinds. The five learners compared in E6 are:

| # | kind | Family | Notes |
|---|---|---|---|
| 1 | `ridge` | Linear, L2-regularised | exists |
| 2 | `mixed_effects` | Linear mixed model, random intercept + random slope on `stress_dev` per participant | new, `statsmodels.MixedLM` |
| 3 | `random_forest` | Bagged trees | new, `RandomForestRegressor` |
| 4 | `hgb_monotone` | Gradient boosting with monotone stress constraints | exists (main model) |
| 5 | `mlp` | Small neural network | new, `MLPRegressor` |

Keep `hgb` (unconstrained) only as an ablation, not one of the five.

Implementation notes (`app/modeling.py`):
- `random_forest`: `make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
  RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=seed))`.
- `mlp`: `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
  MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=500, random_state=seed))`.
- `mixed_effects`: write a small wrapper class `MixedEffectsRegressor` with
  `fit(X, y, groups)` / `predict(X, groups=None)`. Impute and standardise with statistics from the
  training data only. Fixed effects = the feature set; random effects `re_formula="~stress_dev"`.
  For participants not seen in training (the held-out person in leave-one-participant-out) predict with fixed effects
  only; for seen participants add their BLUP random effects. Catch convergence warnings and fall
  back to random intercept only if the random-slope model fails; record which one was used.
  `S2SModel._fit_core` must pass `groups=df["participant_id"]` for this kind.
- All five use the same `anchor_baseline` logic (predict SE minus the personal baseline).
- Add the new kinds to `MODEL_KINDS` and to `TrainRequest.kind` in `app/schemas.py`.
- Add `statsmodels>=0.14` to `requirements.txt`.

Tests: each new kind fits and predicts on a small synthetic set; `mixed_effects` predicts for an
unseen participant; predictions stay within 0–100.

## Task 2: weights
All weights are chosen without looking at test participants.

**2a. Recency-weighted personal baseline (most likely to help).**
In `features._per_participant` add `se_baseline_ewm` = exponentially weighted mean of past
nights' SE (`se_prev.ewm(halflife=H, min_periods=1).mean()`; `se_prev` is already in the past, so
no shift is needed beyond what exists). Add `se_n_past` = number of past nights with SE.
Add `config.BASELINE_HALFLIFE_DAYS` (default 7, pre-declared).
`S2SModel` gets `baseline_mode` in {`"expanding"` (current), `"ewm"`, `"shrunk"`}; it controls both
the anchor and the `se_baseline` feature. Add baseline kinds `personal_baseline_ewm` and
`personal_baseline_shrunk`.

**2b. Shrinkage weight for new users.**
`"shrunk"`: baseline = (n * person_mean + k * train_mean) / (n + k), with n = `se_n_past`,
`train_mean` from the training fold, k = `config.SHRINK_K` (default 7). Computed in the model, not
in features, because `train_mean` depends on the fold.

**2c. Participant-balanced sample weights.**
`sample_weighting="balanced"`: weight each row by 1 / (that participant's number of training rows),
normalised to mean 1, so people with many nights do not dominate. Pass `sample_weight` to estimators
that accept it (ridge, random forest, boosting; check `MLPRegressor.fit` in the installed scikit-learn
and skip with a recorded note if unsupported). Not applied to `mixed_effects`.

**2d. Poor-night weights.**
`sample_weighting="poor_nights"` with `poor_weight` λ: weight = 1 + λ·[se_next < 85]. Try λ in
{1, 2}. Expect better AUROC for poor nights and possibly worse MAE; report both.

**2e. Weighted ensemble (stacking).**
New kind `ensemble`. Inside each OUTER training fold: get out-of-fold predictions of the five
models with an inner `GroupKFold(5)` over training participants, then find non-negative weights
summing to 1 that minimise squared error (`scipy.optimize.nnls`, then normalise; if all zero use
equal weights). Refit the five models on the whole outer training fold and combine with those
weights. Store the weights on the model. The monotone guarantee does not hold for the ensemble;
report its violation rate.

Tests: `se_baseline_ewm` and `se_n_past` do not change when future rows change (leakage test like
`test_future_does_not_change_past_features`); shrunk baseline equals the formula; ensemble weights
are >= 0 and sum to 1; balanced weights have mean 1.

## Task 3: experiment E6, five-model comparison
Add `e6()` to `scripts/run_experiments.py`.
- Models: the five from Task 1 + `ensemble` + baselines `personal_baseline` and `last_night`.
  Feature set `stress_baseline`, `baseline_mode="expanding"`, no sample weights (weights are E7).
- Same outer folds for every model: true leave-one-participant-out (`participant_splits`, built once and
  reused).
- Synthetic: seeds 42, 43, 44. PMData: one run.
- Report per model: MAE, RMSE, R², within-person R² (`fold_r2_mean`), AUROC for SE < 85,
  90% coverage, interval width, monotonicity-violation rate, estimated stress gain, runtime.
- **Per-participant MAE** for every model (one value per held-out person).
- Statistics over participants:
  - Friedman test across all models (`scipy.stats.friedmanchisquare`) and mean rank per model.
  - Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) of each model vs `personal_baseline`
    and vs the lowest-MAE model, Holm-corrected.
  - Bootstrap 95% CI (2,000 resamples of participants, fixed seed) of each model's MAE minus the
    personal baseline's MAE.
- Verdict, written automatically to `results/<source>/E6_summary.md`:
  "Best model = X" only if X beats every other model with Holm-adjusted p < 0.05; otherwise
  "No model is significantly better than <name>; the simplest of the tied models is <name>."
- Outputs: `E6_model_comparison.csv`, `E6_per_participant_mae.csv`, `E6_pairwise_tests.csv`,
  `E6_ensemble_weights.csv`, `E6_summary.md`.
- Keep runtime reasonable: conformal calibration on for the final metrics, off for the ensemble's
  inner members.

## Task 4: experiment E7, does weighting help?
Add `e7()`. For `ridge`, `hgb_monotone` and the best model from E6:
- `baseline_mode`: expanding, ewm with H in {3, 7, 14, 30}, shrunk with k in {3, 7, 14}.
- `sample_weighting`: none, balanced, poor_nights (λ = 1, 2).
Same folds, same statistics as E6 against the unweighted version of each model.
The main result uses the pre-declared settings (H = 7, k = 7); the grids are a sensitivity
analysis. Do not pick the grid winner and report it as if pre-declared.
Outputs: `E7_weights.csv`, `E7_summary.md`.

## Task 5: API
- `TrainRequest`: new `kind` values, `baseline_mode`, `sample_weighting`, `poor_weight`.
- `GET /models/compare`: return `results/<source>/E6_model_comparison.csv` and `E6_summary.md`
  for `source` in {synthetic, pmdata}; 404 if not run yet.
- `/metrics` report includes the ensemble weights when `kind="ensemble"`.
- Tests for the new request fields and endpoint.

## Task 6: run and summarise
```
python -m pytest -q
python scripts/run_experiments.py --only E6 E7
python scripts/run_experiments.py --source pmdata --only E6 E7
```
Then summarise for the user, in plain language: the E6 table (PMData first, synthetic second),
the verdict sentence, which weighting helped and by how much, with p-values. If nothing beats the
personal baseline, say so plainly.

## Optional later tasks (ask the user first)
- **E8 person-specific stress sensitivity:** per participant, within-person slope of next-night SE
  on stress with a within-person permutation test; Benjamini–Hochberg across the 16 people; report
  how many show a significant effect and in which direction; compare with the mixed model's random
  slopes.
- **E9 both directions:** same leakage-safe design for "tonight's SE -> tomorrow's stress" vs
  "today's stress -> tonight's SE". Check the hour distribution of `effective_time_frame` in
  `wellness.csv` first to confirm stress is reported in the morning.
- **E10 calibrated power analysis:** synthetic SCM calibrated to PMData (`calibrate_from_real`)
  with effect sizes 0, 0.25, 0.5, 1.0, 1.5 SE points per stress level, 20 simulations each;
  power = share with permutation p <= 0.05; report the smallest effect detected 80% of the time.

## Pre-specified analyses E11 and E12 (written before any code was run or any number was seen)

Both use the night-filtered PMData (a sleep log is a night only if it starts 18:00-06:00 local time), leave-one-participant-out
folds, and are labelled as new, pre-specified analyses. Existing results are not changed; new files only
(`results/pmdata/E11_*`, `E12_*`).

### E11 Timing audit
**Hypothesis H1.** Wellness inputs reported the morning AFTER a night make that night look more predictable than inputs
reported the day BEFORE it.

**Design.** For every target night n (the night that ends on the morning of day e), the SAME night is predicted under three
input alignments. Only nights for which ALL three input sets (and the target) exist are kept, so every alignment is scored on
identical rows ("exist" = no missing value among the inputs; nothing is imputed for this selection):
- **A, strict:** day e-1 fatigue, mood, readiness, soreness, stress (reported before the night) -> SE of night n.
- **B, morning-after:** day e fatigue, mood, readiness, soreness, stress (reported after waking; NOT sleep_quality or
  sleep_duration_h) -> SE of night n.
- **C, base-paper style:** the same five items on days e-3, e-2, e-1 and e (20 inputs) plus the SE of the previous night
  (the night ending on the morning of day e-1) -> SE of night n.
All alignments also receive the personal baseline computed from the nights before n (mean SE of nights ending on or before the
morning of day e-1; the training mean when there is no history), as a feature and as the anchor of the target (SE minus
baseline), exactly as in the main model. Reference row: the personal baseline alone (no wellness inputs).
**B and C use information that arrives after the night: they are audit models, not forecasting models, and must never be
used to forecast.**

**Primary test.** Ridge (alpha = 1, median imputation and standardisation fitted on the training participants only);
per-participant MAE on the common rows; two-sided paired Wilcoxon signed-rank test over participants, **B vs A and C vs A,
Holm-adjusted over these two tests**, alpha = 0.05. **H1 is supported only if** at least one of the two comparisons has Holm
p < 0.05 AND the later alignment (B or C) has the lower mean per-participant MAE; otherwise H1 is not supported (a tie).
95% participant-bootstrap CIs (2,000 resamples) of the MAE differences are reported.

**Secondary (reported, not part of the verdict):** random forest (300 trees, min_samples_leaf 20, max_features 0.5) with the
same comparisons; pooled R2; out-of-fold block permutation importance of each wellness item under B (MAE increase when the
item is shuffled within the held-out participant's rows; 10 repeats, ridge and random forest).

### E12 Equivalence test (TOST) of the stress effect
**Question.** Can the ridge stress effect under strict alignment be shown to be negligible?
**Estimate.** The same quantity as E5: the leave-one-participant-out out-of-fold ridge (`feature_set` stress_baseline)
"SE gain if today's stress were one level lower", averaged over nights with stress >= 2 (positive = lower stress is
better for sleep). **Bounds:** +-0.5 SE points per stress level (the smallest effect E10 detects with 80% power).
**Procedure.** Participant-cluster bootstrap (2,000 resamples, seed 20240601) of the pooled estimate (whole participants
resampled; the out-of-fold models are not refitted); 90% percentile CI; two one-sided bootstrap p-values,
p_lower for H0: effect <= -0.5 and p_upper for H0: effect >= +0.5, each as (1 + count)/(2,001); TOST p = the larger of the two.
**Conclusion rule.** Equivalence within +-0.5 is concluded if both one-sided p < 0.05 (equivalently the 90% CI lies inside
(-0.5, +0.5)); otherwise equivalence is NOT shown (which is not evidence of an effect).

## Pre-specified E13: MMASH sanity check (written before any MMASH analysis was run)

**Status:** new pre-specified analysis, **exploratory and between-person** (one night per participant, 22 people at most). It checks
whether the direction of the stress-sleep association seen in the literature appears in an independent dataset; it is not a forecasting
model and not a test of the within-person effect studied in PMData. Associations, not causal effects.

**Data.** MMASH (PhysioNet "Multilevel monitoring of activity and sleep in healthy people", v1.0.0). The path in the request was a
placeholder; the folder found on this machine is
`C:\Users\rkred\Downloads\mmash-1.0.0\multilevel-monitoring-of-activity-and-sleep-in-healthy-people-1.0.0\DataPaper\user_1 ... user_22`.
Only `user_info.csv`, `sleep.csv`, `questionnaire.csv`, `saliva.csv` and `RR.csv` are used (Actigraph.csv and Activity.csv are not).
**Disclosure:** before writing this section I listed file names and header rows and, by accident, printed the questionnaire scores
(Daily_stress, STAI1, STAI2) of users 1-20 together with the in-bed times of the sleep files; I did **not** look at any
sleep-efficiency value. Facts found at that point and handled by the rules below: user_11 has no sleep rows, user_21 has no saliva file,
user_7 has STAI2 = 0 (outside the possible range 20-80), user_1 has two in-bed periods in the same night.

**Outcome.** Actigraphic sleep efficiency of the night = 100 x (sum of "Total Sleep Time (TST)") / (sum of "Total Minutes in Bed") over all
rows of `sleep.csv` whose in-bed time is between 18:00 and 06:00 (the same night definition as the PMData correction; all rows found
satisfy it). A participant without such a row is excluded from every analysis.

**Timing rule (same as E11 alignment A: nothing measured after the sleep).** Allowed: the Daily Stress Inventory (`Daily_stress`) and
STAI scores (`STAI1` = state anxiety, `STAI2` = trait anxiety, Spielberger Form Y; values outside 20-80 are treated as missing), the
saliva sample labelled "before sleep" (`Cortisol NORM`), and RR intervals recorded before the in-bed time. Never used: the "wake up"
saliva sample, the `panas_*_9+1` items (next morning), MEQ and PSQI (not stress measures), and anything from Actigraph/Activity.
Caveat stated in advance: `questionnaire.csv` carries no timestamp, so "completed before the sleep" is taken from the dataset's design
(questionnaires belong to the monitoring day) and cannot be verified from the files.

**Daytime HRV.** RR intervals between the start of the recording and the in-bed time (bed time from `In Bed Date` / `In Bed Time`;
`day` and clock `time` of RR.csv give the absolute time). An interval is valid if 0.3 <= ibi <= 2.0 s; a successive difference counts if both
intervals are valid and |difference| <= 20% of the earlier interval. The record is cut into 5-minute segments that end before the in-bed
time; a segment needs >= 100 valid successive differences; RMSSD (ms) per segment; the participant's HRV = the **median segment RMSSD**
(robust to movement and exercise). Fewer than 3 valid segments = missing.

**Primary (E13).** Spearman correlation across participants between the Daily Stress Inventory score and sleep efficiency.
**H1: the correlation is negative** (more daily stress, lower sleep efficiency). Primary test: one-sided Spearman test for rho < 0
(scipy, alpha = 0.05); also reported: two-sided p and a 95% percentile participant bootstrap CI (2,000 resamples of participants,
seed 20240601; resamples in which a variable is constant are discarded and counted). **H1 is supported only if the one-sided p < 0.05
(with rho < 0); otherwise it is not supported.**

**Secondary (reported, not in the verdict), one family, Holm over 4 two-sided Spearman tests:** STAI state anxiety, STAI trait anxiety,
before-sleep cortisol, daytime HRV (median 5-minute RMSSD) vs sleep efficiency. Expected directions (not part of the test): negative for
anxiety and cortisol, positive for HRV.

**Minimum detectable correlation.** Stated for n = 22 and for the n actually available: smallest |rho| detectable with 80% power at alpha = 0.05
(one-sided for the primary, two-sided for the secondary family before Holm), Fisher z with the Fieller variance factor
(1 + rho^2/2) for Spearman. With 22 people only large correlations can be detected; a non-significant result is not evidence of no
association.

## E14 (approved): LifeSnaps replication

**Status: APPROVED with the decisions below. These rules were written BEFORE any LifeSnaps model was run and supersede the proposal text
further down wherever they differ.** Phase 1 (structure only) and the power simulation below use no stress-sleep association. The two CSVs
were copied to `data/raw/lifesnaps/` (byte-identical to the originals, md5 checked) and only those copies are used.

### Approved rules
1. **Outcome:** computed SE = 100 x minutesAsleep / (minutesAsleep + minutesAwake) (the PMData definition) is primary. Fitbit's own
   `sleep_efficiency` is a sensitivity check only.
2. **Input:** from the hourly file, SEMA answers made **09:00-20:59 only** (hours 9 to 20). Primary input = the **share of that day's answers
   that mark TENSE/ANXIOUS** (0 to 1; an answer = an hourly row with a TENSE/ANXIOUS value). "Any tense answer" (the day's maximum) is a
   sensitivity check. **De-duplication of the hourly file** (rule fixed after looking at the 70 duplicated keys, before any model): rows
   are duplicates when (id, date, hour) repeat; the first row in file order is kept. Found: 70 extra rows over 70 keys; 69 keys are identical in
   every column, 1 key differs only in heart-rate zone minutes; none of the 70 keys holds a SEMA answer (136 of 140 rows are at hour 0), so
   de-duplication cannot change any tension value.
3. **Alignment:** primary = tension share on day D-1 for the night ending on the morning of day D (leakage-safe under either night
   convention). **Sensitivity, labelled:** same-day D answers made before 21:00 (09:00-20:59 of day D); valid only if row D is the night that
   STARTS on D; under the evidence in Phase 1 (row D = night ending on D) these answers follow the night, so this run is an audit, not a forecast.
4. **Personal baseline:** mean of the nights ending on or before day D-1 (the training mean when there is none), as feature and as anchor of the
   target (SE minus baseline). Ridge, random forest and the personal baseline are scored on **identical rows** (tested).
5. **Nights:** time in bed (minutesAsleep + minutesAwake) between **180 and 960 minutes**, and minutesAsleep > 0. **Limitation (stated in
   advance):** without start times, long daytime sleeps (for example shift-work sleep) inside this range cannot be detected, so the 18:00-06:00
   rule of PMData cannot be applied.
6. **Analysis set:** participants with **>= 20 eligible nights** (primary); **>= 10** as a sensitivity analysis. An eligible night = valid
   outcome (rule 5) AND a tension share on day D-1 (rule 2). The number of participants and nights lost at every step is reported.
7. **TOST bound:** NOT +-0.5. It equals the effect (SE points, tension share 0 vs 1) detected with 80% power, from the power simulation below,
   which is run first; the number is written into this file before any model is run. The 90% CI is reported.

Primary test, secondary tests and exclusions otherwise exactly as in the proposal (H1: ridge better than the personal baseline, paired
two-sided Wilcoxon over participants, alpha 0.05, a tie otherwise; secondary Holm over 2: random forest vs baseline and the 199-permutation
within-person permutation test of the ridge effect; TOST reported with its own rule; all Fitbit stress and night-physiology columns excluded).

### Model inputs and the effect (fixed now)
- Features (all from days before the night): `t1` = tension share on day D-1; `t3` = mean of the shares on the available days among D-3..D-1;
  `tdev` = t1 minus the person's mean share over days before D-1 (missing when there is no history; median-imputed with an indicator);
  `baseline` (rule 4). Ridge: alpha 1, median imputation with indicators, standardisation. Random forest: 300 trees, min_samples_leaf 20,
  max_features 0.5. Leave-one-participant-out folds, identical for all models, everything data-dependent fitted on training participants.
- **Effect (E5-type quantity):** the mean over held-out nights of the predicted SE with t1 = 0 minus the predicted SE with t1 = 1 (t3 and tdev
  recomputed for the changed t1); positive = lower tension, better sleep. Unit: SE points per tension share 0 vs 1.
- **Permutation test:** the person's tension features (t1, t3, tdev and their helper columns) are shuffled together among the person's own
  nights; 199 permutations; one-sided p = (1 + count(null >= observed)) / 200.
- **TOST:** participant-cluster bootstrap of the pooled per-night effect (2,000 resamples, seed 20240601; out-of-fold models not refitted), 90%
  percentile CI, p_lower for H0 effect <= -bound and p_upper for H0 effect >= +bound; equivalence if both < 0.05.

### Step 0, pre-specified power simulation (run before any model; calibrated on marginal distributions only)
- **Calibration (only marginals; no quantity that involves tension and SE together):** participant night counts of the primary analysis set
  (counted after rules 5-6); distribution of person-level mean tension share and of the number of answers per day (1, 2, 3 or 4) in the 09:00-20:59
  window; the lag-1 autocorrelation of the day-level share; between-person mean and SD of SE, pooled within-person SD and lag-1 autocorrelation of SE.
- **Generator:** for each participant, n_i consecutive nights; tension share per day from a persistent person-level process matched to those
  marginals; SE_t = mu_i + e_t - beta x share_(t-1), with mu_i between-person, e_t an AR(1) series; **beta = the SE gain from share 0 to share 1**.
  Real missing days are not simulated (so the power is somewhat optimistic; stated limitation).
- **Test and replication:** the pre-specified ridge effect with the **one-sided permutation test** (alpha 0.05), on the same feature code and
  leave-one-participant-out folds as the real analysis, **99 permutations per simulated study** (199 in the real analysis), **40 simulated
  studies per beta**, seeds fixed, the same 40 data seeds for every beta. Grid beta = 0, 0.5, 1, 2, 3, 4, 6, 8 SE points, extended by doubling
  until the power reaches 0.80 (maximum 16).
- **Bound:** the beta at which the linearly interpolated power curve first reaches 0.80, **rounded up to the next 0.05 SE points**. Also
  reported: the false-positive rate at beta = 0 and the Wilson 95% CIs of the power values.

**E14 TOST bound (SE points, tension share 0 vs 1): 0.80**

Power simulation result (run before any model; `results/lifesnaps/E14_power_summary.md`, `E14_power.csv`): primary analysis set of 31 participants / 1,447 eligible nights; 40 simulated studies per effect size, 99 permutations; power 0.03 at beta = 0 (false-positive rate), 0.53 at 0.5, 1.00 at 1, 2, 3, 4, 6, 8 SE points. The interpolated 80% point is 0.789 SE points, rounded up to the next 0.05 = **0.80 SE points (tension share 0 vs 1)**. The grid is coarse between 0.5 and 1 (power jumps from 0.53 to 1.00), so the interpolated value is approximate; the rule fixed in advance is applied as written. The TOST in the models stage therefore uses +-0.80.

---
The text below is the Phase 1 proposal, kept as written; where it differs from the approved rules above, the approved rules apply.

### (Phase 1 proposal text, superseded where different)

**Status: PROPOSAL ONLY. Phase 1 looked at the structure of the two files (column names, missingness, timing, counts). No model was fitted
and no stress-sleep association was computed. Nothing below is final until it is approved; no model will be run before that.**
Files were read as untrusted data (parsed as CSV only). They were not in `data/raw/lifesnaps/` as expected but in
`C:\Users\rkred\Downloads\` (`daily_fitbit_sema_df_unprocessed.csv`, `hourly_fitbit_sema_df_unprocessed.csv`); they would be copied or
pointed to (`S2S_LIFESNAPS_DIR`) once approved.

### 1. What the data contain (Phase 1 findings)
- **Daily file:** 7,410 participant-days, 71 participants, 2021-04-08 to 2022-01-22, 62 columns, 64 / 88 / 244 days per participant
  (min / median / max), no duplicate (id, date). **Hourly file:** 159,508 rows, 71 participants, 38 columns, 70 duplicated (id, date, hour) rows.
- **Sleep columns (daily; all 52.1% missing, i.e. 3,551 nights from 69 participants):** `sleep_duration` (milliseconds; equals minutesAsleep +
  minutesAwake, i.e. time in bed), `minutesAsleep`, `minutesAwake`, `minutesToFallAsleep`, `minutesAfterWakeup`, `sleep_efficiency`; stage
  ratios `sleep_deep_ratio`, `sleep_wake_ratio`, `sleep_light_ratio`, `sleep_rem_ratio` (55.5% missing). **There is no start-time, end-time or
  bed-time column.**
- **Fitbit's `sleep_efficiency` is not the PMData definition:** mean 93.8 (SD 6.3) vs 87.6 (SD 3.7) for 100 x minutesAsleep / (minutesAsleep +
  minutesAwake), the definition used for PMData; correlation between the two only 0.30.
- **Self-reported stress (SEMA).** Only one item is stress-like: `TENSE/ANXIOUS`. SEMA items are **binary 0/1 flags** per prompt (ALERT, HAPPY,
  NEUTRAL, RESTED/RELAXED, SAD, TENSE/ANXIOUS, TIRED; context flags ENTERTAINMENT, GYM, HOME, HOME_OFFICE, OTHER, OUTDOORS, TRANSIT,
  WORK/SCHOOL). Available for 2,290 participant-days (69.1% missing; 5,029 hourly answers) from 63 participants; tense/anxious = 1 on 22.0% of
  reported days; 12 of the 63 participants never vary. The daily value equals the **maximum** of that day's hourly answers (matches 100%).
  Timing (hourly file, local time; heart rate bottoms out at 04-05h, so the clock looks local): answers at 09-23h, peaks at 10h, 15h and 20h
  (prompts), 1-3 answers per day (1: 603 days, 2: 649, 3: 1,024, 4: 14); 21.3% of answers 06-11h, 38.3% 12-17h, 21.2% 18-20h,
  **18.6% at 21-23h**, 0.5% before 06h (25 answers at 00-02h). Without a bed time we cannot tell whether a late answer precedes sleep.
- **Fitbit stress-related columns (all excluded as inputs, see section 4):** `stress_score`, `sleep_points_percentage`,
  `exertion_points_percentage`, `responsiveness_points_percentage` (the Stress Management score and its components; 74.7% missing, 1,876 days,
  37 participants); night-time physiology that belongs to the sleep itself: `rmssd`, `nremhr` (66.6% missing), `full_sleep_breathing_rate` (66.3%),
  `nightly_temperature` (54.7%), `daily_temperature_variation` (55.4%), `spo2` (82.9%); `resting_hr` (40.3%, derived partly from the night);
  `scl_avg` (electrodermal activity; 94.9% missing, 2 participants only, unusable); `mindfulness_session`.
- **Which night does a daily sleep row describe?** No timestamp, so this is an inference: heart rate at 02-04h of date D is related to
  minutesAsleep on date D (Spearman -0.13) and not to the night after (-0.02), i.e. the row on date D is the night that ENDED on date D (Fitbit's
  dateOfSleep convention, the same as PMData's `se_prev`). Moderate evidence only.
- **Naps cannot be excluded with the 18:00-06:00 rule** (no start time). Only crude proxies exist: time in bed < 180 min in 95 of 3,551 records
  (2.7%; 62 below 120 min; the shortest is 60 min) are likely naps or fragments. Long daytime sleeps (a shift-work pattern like PMData participant
  p16) are undetectable. A heart-rate heuristic is unreliable (17 of 67 participants have their daily heart-rate minimum outside 01-07h, probably
  watch-off nights as much as shift work).
- **Feasibility of a strict design** (sleep on date D, SEMA on D-1, consecutive days): 1,763 nights from 55 participants (median 29 per
  participant; 33 participants have >= 20, 26 have >= 30); using only answers made 06:00-20:59: **1,712 nights, 54 participants, 32 with >= 20**; the
  previous-day flag is 1 on 21.7% of these nights.

### 2. Primary hypothesis and test (proposed)
**H1 (directional, pre-registered).** Using only information available before the night, adding the previous day's self-reported tension to the
personal baseline improves the leave-one-participant-out forecast of the night's sleep efficiency (lower MAE than the personal baseline alone).
**Primary test:** ridge (baseline + strict stress inputs) vs the personal baseline, per-participant MAE, two-sided paired Wilcoxon signed-rank over
participants, alpha = 0.05. **H1 is supported only if p < 0.05 and ridge has the lower mean per-participant MAE; otherwise it is a tie and the
simpler baseline is preferred** (the E6 rule). 95% participant-bootstrap CI of the difference is reported.
**Secondary (Holm over two):** random forest vs the personal baseline (same test) and the within-person permutation test of the ridge stress effect
(E5 style: the person's stress features are shuffled among their own days, **199 permutations**, one-sided p for observed > null). **Reported with
its own rule, not part of the verdict:** the TOST equivalence test of the ridge stress effect (E12 procedure: participant-cluster bootstrap, 2,000
resamples, 90% CI, two one-sided p-values) with bounds **+-0.5 SE points**. Note the unit: PMData's +-0.5 is per one-level step on a 1-5 scale;
here the effect is "SE gain if the day had been rated not tense instead of tense" (a binary contrast), so the numerical bound is the same but the
unit is not.
**Step 0 (before any model):** an E10-style calibrated power simulation for this binary design (calibrated on marginal distributions only) to state
the minimum detectable effect; if it exceeds 0.5 the TOST is declared underpowered in advance.

### 3. Design (same leakage-safe design as E5/E6/E12)
- **Outcome:** SE = 100 x minutesAsleep / (minutesAsleep + minutesAwake) (the PMData definition) for the night ending on date D. Excluded: time in
  bed < 180 min (the PMData minimum; 95 records) and minutesAsleep = 0 (1 record). Sensitivity: Fitbit's own `sleep_efficiency` as the outcome.
- **Inputs (strict alignment, nothing from the night or later):** the `TENSE/ANXIOUS` flag of day D-1 recomputed from the hourly file as the maximum
  over answers made 06:00-20:59 (duplicates removed), its mean over days D-3..D-1 (available days), its deviation from the person's own past mean;
  all plus the personal SE baseline from nights ending before D (training mean when there is no history). Nights without a D-1 report are dropped,
  nothing is imputed for the selection. Sensitivity: answers at any hour; and the morning-after alignment (day D) as an E11-style audit only.
- **Models:** personal baseline; ridge (alpha 1, median imputation with indicators, standardisation); random forest (300 trees, min_samples_leaf 20,
  max_features 0.5); leave-one-participant-out folds identical for all models; everything data-dependent fitted on training participants only.
- **Analysis set:** participants with >= 20 eligible nights (about 32); sensitivity with all 54.
- **Stress effect:** the E5 quantity, mean over nights with the previous-day flag = 1 of the predicted SE gain if that flag were 0.

### 4. What will be excluded, and why
- **All Fitbit stress columns** (`stress_score` and its three component percentages): the score and its components include last night's sleep or
  night-time HRV, so using them would let sleep predict sleep.
- **Night-derived physiology** (`rmssd`, `nremhr`, `full_sleep_breathing_rate`, `nightly_temperature`, `daily_temperature_variation`, `spo2`) and
  `resting_hr`: measured during, or derived from, the sleep period itself.
- **`scl_avg`:** 2 participants only. **Other SEMA mood items** (TIRED, RESTED/RELAXED, ...): proxies for the previous night's sleep, not stress.
- **Activity, calories, steps, location flags:** not part of the stress question; no extra controls beyond the personal baseline.
- **SEMA answers at 21:00 or later and at 00:00-05:59** in the primary analysis (18.6% + 0.5% of answers): without a bed time they may follow sleep onset.
- **Participants with < 20 eligible nights** from the analysis set; **nights with time in bed < 180 min**; nights without a report on D-1.

### 5. Known limitations to state in the write-up
Binary self-report (a coarse stress measure; effects per "tense vs not" are not comparable with the 1-5 PMData scale); no sleep start time, so naps,
shift-work sleep and the exact night cannot be verified, and the 18:00-06:00 rule cannot be applied; the Fitbit `sleep_efficiency` column is a
different quantity from the PMData one; strongly unbalanced participants; much missing data (watch wear and prompt compliance); about 32 usable
participants. Associations, not causal effects.

### 6. Decisions needed from you before anything is run
1. Outcome definition: computed SE (proposed, matches PMData) as primary, Fitbit's column as sensitivity?
2. SEMA cut-off at 20:59 and the use of the hourly file (rather than the daily maximum)?
3. Analysis set >= 20 eligible nights?
4. The TOST bound +-0.5 for the binary contrast (and the power step 0)?
5. How to treat the missing nap rule: time-in-bed >= 180 min only, or additional exclusions?
6. Where the data should live (`data/raw/lifesnaps/`) and whether to copy them there.
