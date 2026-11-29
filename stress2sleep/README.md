# Stress2Sleep

Forecast **tonight's sleep efficiency** (SE = minutes asleep ÷ time in bed × 100) from **today's stress**, using only what is known before bedtime.

- Base paper: Gan, Dao & Zettsu, *Monitoring and Improving Personalized Sleep Quality from Long-Term Lifelogs*, IEEE BigData 2022 ([arXiv:2211.12778](https://arxiv.org/abs/2211.12778)).
- Real data: **PMData** (16 people, ~5 months) — only `wellness.csv` + `sleep.json` per person are needed, not the full 3.25 GB.
- Synthetic data: a physiology-informed structural causal model with **known ground truth**.

## What is new compared with the base paper

| # | Contribution | Where in the code |
|---|---|---|
| C1 | Strict "today → tonight" timeline; target is never an input; leakage unit tests | `app/features.py`, `tests/test_features.py` |
| C2 | Person-relative stress (deviation from one's own past mean, z-score, 3-day load, high-stress streak) and a baseline-anchored target | `app/features.py`, `app/modeling.py` |
| C3 | Monotone gradient boosting: more stress can never raise predicted SE; monotonicity-violation rate as a metric | `app/modeling.py`, `app/evaluation.py` |
| C4 | Synthetic SCM (stress → arousal → latency/WASO → SE) for effect recovery, null control, power analysis, augmentation (calibrated on training folds only) and a permutation test | `app/data/synthetic.py`, `scripts/run_experiments.py` |
| C5 | 90% cross-conformal intervals, P(SE < 85%), and a what-if curve over stress levels | `app/modeling.py`, `app/explain.py` |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                         # 19 tests, ~10 s

# Synthetic experiments (no download needed), ~15-20 min on a laptop
python scripts/run_experiments.py           # or: --only E1 E2
# Results: results/synthetic/E1_benchmark.csv ... E5_permutation_test.csv

# API
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

## Real data (PMData)

```bash
python scripts/download_pmdata.py           # 32 small files -> data/raw/pmdata/pXX/...
python scripts/run_experiments.py --source pmdata
```

Then in the API: `POST /train` with `{"source": "pmdata"}`.

Layout expected (download by hand from https://datasets.simula.no/pmdata if the script cannot reach the mirror):

```
data/raw/pmdata/p01/pmsys/wellness.csv
data/raw/pmdata/p01/fitbit/sleep.json
...
```

**Check the stress direction.** PMSys follows the McLean wellness scale (1 = highly stressed, 5 = very relaxed); the loader flips it so that internally 5 = highly stressed. It logs the correlation between raw stress and mood as a check. If your copy already uses 5 = highly stressed, set `S2S_PMDATA_STRESS_HIGHER_IS_RELAXED=false`.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status and loaded-model summary |
| GET | `/dataset/info` | Whether PMData files are present, with counts and SE statistics |
| POST | `/synthetic/generate` | Generate an SCM dataset (set `effect_scale: 0` for a null control) |
| POST | `/train` | Train + evaluate (leave-one-participant-out, temporal split, baselines) and save the model |
| GET | `/metrics` | Last training report (includes `ensemble_weights` when `kind` is `ensemble`) |
| GET | `/models/compare?source=synthetic\|pmdata` | Saved E6 five-model comparison table and verdict; 404 until `python scripts/run_experiments.py [--source pmdata] --only E6` has been run |
| POST | `/predict` | Tonight's SE, 90% interval, P(SE < 85%) from a short daily history |
| POST | `/what-if` | Predicted SE for stress 1–5 today, gain if stress were one level lower |

Example:

```bash
curl -X POST localhost:8000/train -H "Content-Type: application/json" \
     -d '{"source":"synthetic","kind":"hgb_monotone","feature_set":"stress_baseline"}'

curl -X POST localhost:8000/what-if -H "Content-Type: application/json" -d '{
  "history": [
    {"date": "2024-03-01", "stress": 2, "se_last_night": 91},
    {"date": "2024-03-02", "stress": 3, "se_last_night": 90},
    {"date": "2024-03-03", "stress": 4, "se_last_night": 88}
  ]}'
```

`stress` is 1 (very relaxed) … 5 (highly stressed). The last entry is today.

`/train` options: `kind` is one of `ridge`, `mixed_effects`, `random_forest`, `hgb_monotone` (default), `mlp`, `ensemble` (stacks those five; slow with `evaluate: true`), plus `hgb` (unconstrained ablation) and `mixed_effects_anchored` (post-hoc variant of `mixed_effects`). `baseline_mode` (`expanding`, `ewm`, `shrunk`) chooses the personal-baseline weighting, and `sample_weighting` (`none`, `balanced`, `poor_nights` with `poor_weight`) the training-row weights; weights are not applied to the mixed-effects models. What-if curves and importances describe the model, not a causal effect of stress on sleep.

## Evaluation protocol

- **Participant-held-out**: true leave-one-participant-out (one fold per person, `GroupKFold` with `n_splits` = number of participants); only the E3 sample-size sweep caps the folds at 8. Inner calibration/stacking folds are 5-fold over the training participants. Synthetic augmentation is generated from training folds only.
- **Temporal**: per person, first 70% of days train, last 30% test.
- Metrics: MAE, RMSE, R², AUROC for SE < 85%, 90% interval coverage and width, monotonicity-violation rate, and (synthetic only) error of the estimated stress effect against the true counterfactual effect.

## Important caveats

- Synthetic results show the pipeline behaves correctly; they are **not** evidence about real people. Report PMData results separately.
- A monotone model reports a small positive "stress effect" even when there is none (E2/E5). Judge the effect with the permutation test (E5), not with the what-if curve alone.
- The what-if curve describes the model, not a causal guarantee for a person.

## Project structure

```
app/
  config.py            settings (override with S2S_* environment variables)
  data/pmdata_loader.py  wellness.csv + sleep.json -> nightly table
  data/synthetic.py    structural causal model, calibration to real data
  features.py          leakage-safe features + what-if recomputation
  modeling.py          baselines, ridge, (monotone) boosting, conformal intervals
  evaluation.py        CV, metrics, permutation test, importances
  explain.py           what-if report
  pipeline.py          load -> features -> train -> report
  schemas.py, main.py  FastAPI
scripts/download_pmdata.py, scripts/run_experiments.py
tests/                 features/leakage, models/SCM, PMData loader (mock files), API
```
