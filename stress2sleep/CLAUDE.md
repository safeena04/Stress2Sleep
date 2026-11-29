# Stress2Sleep: rules for Claude Code

Research backend: forecast tonight's sleep efficiency (SE) from today's stress.
Read `README.md` for the layout and `NEXT_STEPS.md` for the current task list.

## Environment
- Windows, PowerShell, virtual environment in `venv` (activate: `venv\Scripts\activate`).
- Run everything from the folder that contains `README.md`.
- Tests: `python -m pytest -q` (must stay green after every change).
- API: `python -m uvicorn app.main:app --reload` then http://127.0.0.1:8000/docs
- Experiments: `python scripts/run_experiments.py [--source pmdata] [--only E6 E7]`
- Real data lives in `data/raw/pmdata/pXX/{pmsys/wellness.csv, fitbit/sleep.json}` (already downloaded).

## Research rules (never break these)
1. **No leakage.** Row d may only use information known by the evening of day d. `se_next`
   (the night d -> d+1) is the target and is never an input. Personal baselines use past
   nights only (`se_prev` history), never tonight.
2. **Everything data-dependent is fitted on training folds only**: hyperparameters, ensemble
   weights, imputation medians, scalers, population means, synthetic-data calibration, the
   EWMA half-life choice. Never look at the test participant.
3. **Primary evaluation = leave-one-participant-out** (`GroupKFold` over `participant_id` with
   `n_splits` = number of participants, i.e. one fold per person; this is the default of
   `participant_cv` / `participant_splits`). Only the E3 sample-size sweep caps the fold count
   (explicit `max_folds=8`, because of its 32- and 64-participant runs). Inner folds (conformal
   calibration, ensemble stacking) are 5-fold `GroupKFold` over the training participants. The
   temporal split is secondary. Results produced before this protocol (10-fold `GroupKFold` for
   `participant_cv`, 5 folds for the E5 permutation test) are not directly comparable.
4. **Compare every model on the same folds** and report every model, including losers. Do not
   drop or re-run experiments to get a nicer number. The personal-baseline model is the bar to beat.
5. Declare a model "better" only when a paired test over participants says so (see E6 in
   `NEXT_STEPS.md`); otherwise call it a tie and prefer the simpler model.
6. What-if curves and importances describe the model, not causation. Say so in any text you write.
7. Stress is internally 1 = very relaxed ... 5 = highly stressed (the PMData loader flips the
   PMSys scale). Do not change this.

## Code conventions
- Models live in `app/modeling.py` (`S2SModel`, `_make_estimator`, `MODEL_KINDS`).
- Features in `app/features.py`; every stress feature must stay non-decreasing in today's stress
  so the monotone constraint keeps its guarantee.
- Evaluation helpers in `app/evaluation.py` (`participant_cv`, `regression_metrics`,
  `stress_permutation_test`).
- Add a test in `tests/` for every new behaviour, especially leakage (a change to the future must
  not change today's features).
- Keep dependencies small (the user has little disk space). Allowed new dependency: `statsmodels`.
  Do NOT add torch, tensorflow, xgboost, or lightgbm.
- Keep existing results files; write new ones under `results/<source>/`.
